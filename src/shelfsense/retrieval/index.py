"""Build the FAISS index over the article vectors and measure which index type to use.

The two-tower model (:mod:`shelfsense.retrieval.train`) turns every article into a
64-number vector, and a customer into a vector of the same length. "Retrieval" means:
find the 200 article vectors closest to the customer's vector. Because all vectors have
length 1, "closest" = the biggest dot product (inner product).

FAISS is a library that keeps the article vectors in an *index* and answers "which 200
are closest to this one?" quickly. It offers three kinds of index we compare (ADR-002):

``flat``
    Compares the customer with **every** article. Always exact (the reference), but the
    work grows with the catalogue size.
``hnsw``
    A graph where each article is linked to ``m`` neighbours. Search walks the graph
    from article to article towards the customer's vector. ``ef_search`` = how many
    candidates the walk keeps in mind; bigger = more exact but slower.
``ivf``
    Splits the articles into ``nlist`` clusters (k-means) and only searches the
    ``nprobe`` clusters closest to the customer. Bigger ``nprobe`` = more exact but
    slower.

What one benchmark does (``make build-index``):

1. Load ``retriever@staging`` and its encoder from MLflow.
2. Turn every article (test feature snapshot = the newest one, what serving would use)
   and every test-week buyer into vectors.
3. Build each index setting from ``configs/retrieval.yaml`` (``index:``) and measure:
   recall@200 against exact search (what share of the exact top 200 it also finds),
   recall@200 against real test purchases (for information only), p50/p95/p99 time
   for **one** customer at a time on one CPU thread (like one API request), memory
   (size of the saved index) and build time.
4. Choose with ADR-002's rule, which only uses recall-vs-exact, latency and memory,
   never the test purchases: among settings with p95 within the budget, take the best
   recall-vs-exact; any setting within ``recall_tolerance`` of it that uses less
   memory wins (then the lower p95).
5. Save the chosen index (``index.faiss`` + ``index.json`` with the article ids in
   index order and the retriever version it belongs to) in an MLflow run, and tag the
   retriever's model version with where it is, so the two always travel together.
"""

from __future__ import annotations

import json
import logging
import os
import statistics
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Final, Literal

import faiss
import numpy as np
import torch
import yaml

from shelfsense.baselines import DEFAULT_REPORT_DIR
from shelfsense.data.ingest import DEFAULT_OUT_DIR, peak_memory_mb
from shelfsense.eval.metrics import recall_at_k
from shelfsense.retrieval import DEFAULT_CONFIG, RetrievalError

logger = logging.getLogger(__name__)

Kind = Literal["flat", "hnsw", "ivf"]
Vectors = np.ndarray[Any, np.dtype[np.float32]]
Positions = np.ndarray[Any, np.dtype[np.int64]]

DEFAULT_REPORT: Final = DEFAULT_REPORT_DIR / "faiss_index.json"
INDEX_FILE: Final = "index.faiss"
META_FILE: Final = "index.json"
ARTIFACT_FOLDER: Final = "faiss_index"
# Model version tag that says where the index of that retriever version is saved.
INDEX_TAG: Final = "faiss_index_uri"
# Queries run before timing starts (fills CPU caches, so the first ones aren't slow).
WARMUP_QUERIES: Final = 50
# FAISS warns when a cluster gets fewer than this many vectors to learn from.
MIN_POINTS_PER_CLUSTER: Final = 39

# ------------------------------------------------------------------ config


@dataclass(frozen=True)
class IndexConfig:
    """The ``index:`` section of ``configs/retrieval.yaml``."""

    k: int = 200
    hnsw_m: tuple[int, ...] = (16, 32)
    hnsw_ef_construction: int = 200
    hnsw_ef_search: tuple[int, ...] = (200, 400, 800)
    ivf_nlist: tuple[int, ...] = (256, 1024)
    ivf_nprobe: tuple[int, ...] = (8, 16, 32, 64)
    latency_queries: int = 2000
    latency_threads: int = 1
    budget_ms: float = 10.0
    recall_tolerance: float = 0.01
    seed: int = 0

    def __post_init__(self) -> None:
        for name in ("hnsw_m", "hnsw_ef_search", "ivf_nlist", "ivf_nprobe"):
            values = getattr(self, name)
            if not values or any(int(v) < 1 for v in values):
                raise RetrievalError(f"index.{name} must be a list of whole numbers >= 1")
        positive = ("k", "hnsw_ef_construction", "latency_queries", "latency_threads")
        for name in positive:
            if int(getattr(self, name)) < 1:
                raise RetrievalError(f"index.{name} must be >= 1")
        if self.budget_ms <= 0 or not 0 <= self.recall_tolerance < 1:
            raise RetrievalError("index.budget_ms must be > 0 and recall_tolerance in [0, 1)")


def load_index_config(path: Path = DEFAULT_CONFIG) -> IndexConfig:
    """Read the ``index:`` section (all settings have defaults)."""
    document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    raw = document.get("index") or {}
    if not isinstance(raw, dict):
        raise RetrievalError(f"{path}: 'index:' must be a mapping")
    known = {f.name for f in fields(IndexConfig)}
    unknown = set(raw) - known
    if unknown:
        raise RetrievalError(f"Unknown index setting(s): {sorted(unknown)}")
    values: dict[str, Any] = {k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()}
    try:
        return IndexConfig(**values)
    except TypeError as error:
        raise RetrievalError(f"Bad index setting: {error}") from error


# ------------------------------------------------------------------ building


@dataclass(frozen=True)
class IndexSpec:
    """One index setting. ``build`` = what is fixed when the index is built;
    ``search`` = what can change at query time without rebuilding."""

    kind: Kind
    build: dict[str, int] = field(default_factory=dict)
    search: dict[str, int] = field(default_factory=dict)

    @property
    def name(self) -> str:
        parts = [self.kind] + [f"{k}={v}" for k, v in {**self.build, **self.search}.items()]
        return " ".join(parts)


def effective_nlist(nlist: int, n_vectors: int) -> int:
    """``nlist`` lowered so each cluster has at least ~39 vectors to learn from."""
    return max(1, min(nlist, n_vectors // MIN_POINTS_PER_CLUSTER))


def build_index(vectors: Vectors, spec: IndexSpec, seed: int = 0) -> Any:
    """A FAISS index (inner product) holding ``vectors``; row i keeps id i."""
    if vectors.ndim != 2 or vectors.shape[0] == 0:
        raise RetrievalError("Need a non-empty [n_articles, dim] array of vectors")
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    dim = vectors.shape[1]
    index: Any
    if spec.kind == "flat":
        index = faiss.IndexFlatIP(dim)
    elif spec.kind == "hnsw":
        index = faiss.IndexHNSWFlat(dim, spec.build["m"], faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = spec.build["ef_construction"]
    elif spec.kind == "ivf":
        nlist = spec.build["nlist"]
        quantizer = faiss.IndexFlatIP(dim)
        index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
        index.cp.seed = seed  # k-means start points
        index.train(vectors)
    else:  # pragma: no cover - Kind is checked by the type checker
        raise RetrievalError(f"Unknown index kind {spec.kind!r}")
    index.add(vectors)
    set_search_params(index, spec)
    return index


def set_search_params(index: Any, spec: IndexSpec) -> None:
    """Apply ``ef_search`` (HNSW) or ``nprobe`` (IVF); Flat has none."""
    if spec.kind == "hnsw":
        index.hnsw.efSearch = spec.search["ef_search"]
    elif spec.kind == "ivf":
        index.nprobe = spec.search["nprobe"]


def search(index: Any, queries: Vectors, k: int) -> Positions:
    """The positions of the ``k`` closest articles for every query row, best first."""
    k = min(k, int(index.ntotal))
    _, ids = index.search(np.ascontiguousarray(queries, dtype=np.float32), k)
    return np.asarray(ids, dtype=np.int64)


def index_bytes(index: Any) -> int:
    """Size of the index when saved to a file (about what it takes in memory)."""
    return int(faiss.serialize_index(index).size)


# ------------------------------------------------------------------ measuring


def recall_vs_exact(found: Positions, exact: Positions) -> float:
    """Mean share of the exact top-k that the index also found (1.0 = identical sets)."""
    if exact.shape[0] == 0:
        return 0.0
    k = int(exact.shape[1])
    hits = sum(len(set(f.tolist()) & set(e.tolist())) for f, e in zip(found, exact, strict=True))
    return hits / (int(exact.shape[0]) * k)


def recall_vs_purchases(
    found: Positions,
    article_ids: np.ndarray[Any, Any],
    customers: Sequence[str],
    relevant: dict[str, set[str]],
    k: int,
) -> float:
    """Mean Recall@k against what the customers really bought (same as ``evaluate``)."""
    if not customers:
        return 0.0
    ids = article_ids[found[:, :k]]
    total = sum(recall_at_k(ids[row].tolist(), relevant[c], k) for row, c in enumerate(customers))
    return total / len(customers)


def latency_ms(index: Any, queries: Vectors, k: int, threads: int) -> dict[str, float]:
    """p50/p95/p99/mean milliseconds per query, one query at a time on ``threads`` threads."""
    before = faiss.omp_get_max_threads()
    faiss.omp_set_num_threads(threads)
    try:
        queries = np.ascontiguousarray(queries, dtype=np.float32)
        for row in range(min(WARMUP_QUERIES, queries.shape[0])):
            index.search(queries[row : row + 1], k)
        times = []
        for row in range(queries.shape[0]):
            start = time.perf_counter_ns()
            index.search(queries[row : row + 1], k)
            times.append((time.perf_counter_ns() - start) / 1e6)
    finally:
        faiss.omp_set_num_threads(before)
    if len(times) < 2:
        value = times[0] if times else 0.0
        return {"p50": value, "p95": value, "p99": value, "mean": value}
    cuts = statistics.quantiles(times, n=100, method="inclusive")
    return {"p50": cuts[49], "p95": cuts[94], "p99": cuts[98], "mean": statistics.fmean(times)}


@dataclass
class BenchmarkRow:
    """The measurements of one index setting."""

    name: str
    kind: str
    build: dict[str, int]
    search: dict[str, int]
    recall_vs_exact: float
    recall_vs_purchases: float
    latency_ms: dict[str, float]
    memory_mb: float
    build_seconds: float
    fits_budget: bool = False


@dataclass
class Queries:
    """Who the benchmark searches for: test-week buyers and what they bought."""

    vectors: Vectors
    customers: list[str]
    relevant: dict[str, set[str]]


def candidate_specs(config: IndexConfig, n_vectors: int) -> list[list[IndexSpec]]:
    """Every setting to measure, grouped by build (one build serves all its search values)."""
    groups = [[IndexSpec("flat")]]
    for m in config.hnsw_m:
        build = {"m": m, "ef_construction": config.hnsw_ef_construction}
        groups.append([IndexSpec("hnsw", build, {"ef_search": e}) for e in config.hnsw_ef_search])
    seen: set[int] = set()
    for wanted in config.ivf_nlist:
        nlist = effective_nlist(wanted, n_vectors)
        if nlist in seen:
            continue
        seen.add(nlist)
        probes = sorted({min(p, nlist) for p in config.ivf_nprobe})
        groups.append([IndexSpec("ivf", {"nlist": nlist}, {"nprobe": p}) for p in probes])
    return groups


def benchmark(
    items: Vectors,
    queries: Queries,
    article_ids: np.ndarray[Any, Any],
    config: IndexConfig,
) -> list[BenchmarkRow]:
    """Build and measure every setting in ``config`` (Flat first: it is the reference)."""
    k = min(config.k, items.shape[0])
    rng = np.random.default_rng(config.seed)
    n_timed = min(config.latency_queries, queries.vectors.shape[0])
    timed = queries.vectors[np.sort(rng.choice(queries.vectors.shape[0], n_timed, replace=False))]
    rows: list[BenchmarkRow] = []
    exact: Positions | None = None
    for group in candidate_specs(config, items.shape[0]):
        start = time.perf_counter()
        index = build_index(items, group[0], config.seed)
        build_seconds = time.perf_counter() - start
        memory = index_bytes(index) / 2**20
        for spec in group:
            set_search_params(index, spec)
            found = search(index, queries.vectors, k)
            if exact is None:
                exact = found
            row = BenchmarkRow(
                name=spec.name,
                kind=spec.kind,
                build=spec.build,
                search=spec.search,
                recall_vs_exact=recall_vs_exact(found, exact),
                recall_vs_purchases=recall_vs_purchases(
                    found, article_ids, queries.customers, queries.relevant, k
                ),
                latency_ms=latency_ms(index, timed, k, config.latency_threads),
                memory_mb=memory,
                build_seconds=build_seconds,
            )
            row.fits_budget = row.latency_ms["p95"] <= config.budget_ms
            rows.append(row)
            logger.info(
                "%-34s recall vs exact %.4f | p95 %6.2f ms | %6.1f MB | build %5.1f s",
                row.name,
                row.recall_vs_exact,
                row.latency_ms["p95"],
                row.memory_mb,
                row.build_seconds,
            )
    return rows


def choose(rows: Sequence[BenchmarkRow], config: IndexConfig) -> BenchmarkRow:
    """ADR-002's rule (uses recall-vs-exact, p95 and memory; never the purchases).

    Among settings whose p95 fits the budget, find the best recall vs exact. Every
    setting within ``recall_tolerance`` of it counts as "as good"; of those, the one
    with the least memory wins, then the lowest p95. If nothing fits, the fastest
    setting is returned (and the log says the budget is missed).
    """
    fitting = [r for r in rows if r.fits_budget]
    if not fitting:
        logger.warning("No index setting fits the %.1f ms p95 budget.", config.budget_ms)
        return min(rows, key=lambda r: r.latency_ms["p95"])
    best = max(r.recall_vs_exact for r in fitting)
    close = [r for r in fitting if r.recall_vs_exact >= best - config.recall_tolerance - 1e-12]
    return min(close, key=lambda r: (round(r.memory_mb, 1), r.latency_ms["p95"]))


def spec_of(row: BenchmarkRow) -> IndexSpec:
    kind: Kind = row.kind  # type: ignore[assignment]
    return IndexSpec(kind, dict(row.build), dict(row.search))


# ------------------------------------------------------------------ saving / loading


def save_index(
    index: Any,
    article_ids: Sequence[str],
    spec: IndexSpec,
    folder: Path,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write ``index.faiss`` and ``index.json`` (article id of every index row, settings)."""
    folder.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(folder / INDEX_FILE))
    meta = {
        "kind": spec.kind,
        "build": spec.build,
        "search": spec.search,
        "metric": "inner_product",
        "dim": int(index.d),
        "n_articles": int(index.ntotal),
        "faiss_version": faiss.__version__,
        **(extra or {}),
        "article_ids": list(article_ids),
    }
    (folder / META_FILE).write_text(json.dumps(meta), encoding="utf-8")
    return folder


def read_index(folder: Path) -> tuple[Any, dict[str, Any]]:
    """The index and its ``index.json`` (search settings already applied)."""
    meta = json.loads((folder / META_FILE).read_text(encoding="utf-8"))
    index = faiss.read_index(str(folder / INDEX_FILE))
    if int(index.ntotal) != len(meta["article_ids"]):
        raise RetrievalError(f"{folder}: index and article id list have different lengths")
    set_search_params(index, IndexSpec(meta["kind"], meta["build"], meta["search"]))
    return index, meta


def load_index(
    uri: str | None = None, model_name: str = "retriever", alias: str = "staging"
) -> tuple[Any, dict[str, Any]]:
    """Download the index saved for ``models:/<model_name>@<alias>``.

    Fails if that model version has no index, or if the index was built for another
    version (the article vectors would not match the customer vectors).
    """
    import mlflow
    from mlflow.tracking import MlflowClient

    from shelfsense.tracking import tracking_uri

    mlflow.set_tracking_uri(uri or tracking_uri())
    version = MlflowClient().get_model_version_by_alias(model_name, alias)
    location = version.tags.get(INDEX_TAG)
    if not location:
        raise RetrievalError(f"{model_name}@{alias} has no FAISS index. Run `make build-index`.")
    with TemporaryDirectory() as tmp:
        local = Path(mlflow.artifacts.download_artifacts(location, dst_path=tmp))
        index, meta = read_index(local)
    if str(meta.get("retriever_version")) != str(version.version):
        raise RetrievalError(
            f"Index was built for {model_name} version {meta.get('retriever_version')}, "
            f"but {alias} is version {version.version}. Run `make build-index` again."
        )
    return index, meta


# ------------------------------------------------------------------ the whole job


@dataclass
class IndexReport:
    retriever: dict[str, str]
    n_articles: int
    n_queries: int
    n_timed_queries: int
    dim: int
    config: dict[str, Any]
    rows: list[BenchmarkRow]
    chosen: str
    index_uri: str | None = None
    cpu_count: int | None = field(default_factory=os.cpu_count)
    faiss_version: str = faiss.__version__
    seconds: float = 0.0
    peak_memory_mb: float = 0.0

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


def _encode(model: Any, batch: Any, kind: str, batch_size: int = 4096) -> Vectors:
    """Vectors for every row of a ``TowerInput`` (CPU, dropout off)."""
    from shelfsense.retrieval.train import _rows

    model.eval()
    encode = model.user_vectors if kind == "user" else model.item_vectors
    with torch.no_grad():
        parts = [
            encode(_rows(batch, slice(i, i + batch_size))).numpy()
            for i in range(0, batch.batch_size, batch_size)
        ]
    if not parts:
        return np.zeros((0, 0), dtype=np.float32)
    return np.ascontiguousarray(np.concatenate(parts), dtype=np.float32)


def run_benchmark(
    processed_dir: Path = DEFAULT_OUT_DIR,
    config: IndexConfig | None = None,
    uri: str | None = None,
    model_name: str = "retriever",
    alias: str = "staging",
) -> tuple[IndexReport, Any, list[str]]:
    """Measure every setting on the registered retriever; return the report and the
    chosen index (built again from scratch) with its article ids."""
    import mlflow
    from mlflow.tracking import MlflowClient

    from shelfsense.retrieval.train import build_eval_set, load_registered
    from shelfsense.tracking import tracking_uri

    config = config or IndexConfig()
    start = time.perf_counter()
    mlflow.set_tracking_uri(uri or tracking_uri())
    version = MlflowClient().get_model_version_by_alias(model_name, alias)
    model, encoder = load_registered(uri, model_name, alias)
    model = model.cpu()
    logger.info("Loaded %s version %s (@%s).", model_name, version.version, alias)

    test = build_eval_set(processed_dir, "test", encoder, ["train", "val"])
    items = _encode(model, test.items, "item")
    queries = Queries(_encode(model, test.users, "user"), test.customers, test.relevant)
    article_ids = test.article_ids
    logger.info(
        "%s articles, %s test-week buyers to search for, %d-number vectors.",
        f"{items.shape[0]:,}",
        f"{len(queries.customers):,}",
        items.shape[1],
    )
    rows = benchmark(items, queries, article_ids, config)
    chosen = choose(rows, config)
    logger.info("Chosen: %s", chosen.name)
    index = build_index(items, spec_of(chosen), config.seed)
    report = IndexReport(
        retriever={"model_name": model_name, "alias": alias, "version": str(version.version)},
        n_articles=items.shape[0],
        n_queries=len(queries.customers),
        n_timed_queries=min(config.latency_queries, len(queries.customers)),
        dim=items.shape[1],
        config=asdict(config),
        rows=rows,
        chosen=chosen.name,
        seconds=round(time.perf_counter() - start, 1),
        peak_memory_mb=round(peak_memory_mb()),
    )
    return report, index, [str(a) for a in article_ids.tolist()]


def save_in_mlflow(
    report: IndexReport,
    index: Any,
    article_ids: Sequence[str],
    processed_dir: Path,
    config_files: Sequence[Path] = (),
    experiment: str = "retrieval",
    uri: str | None = None,
) -> str:
    """Log the benchmark as one MLflow run with the chosen index in ``faiss_index/``,
    and tag the retriever's model version with where that index is. Returns its URI."""
    from mlflow.tracking import MlflowClient

    from shelfsense.tracking import metric_name, start_run, tracking_uri

    chosen = next(r for r in report.rows if r.name == report.chosen)
    retriever = report.retriever
    with start_run(
        experiment,
        run_name=f"faiss-index-{retriever['model_name']}-v{retriever['version']}",
        params={"model": "faiss-index", "retriever": retriever, "index": report.config},
        processed_dir=processed_dir,
        config_files=config_files,
        tags={"model": "faiss-index", "chosen_index": chosen.name},
        uri=uri,
    ) as run:
        run.log_metrics(
            {
                f"chosen/{metric_name('recall@' + str(report.config['k']))}_vs_exact": (
                    chosen.recall_vs_exact
                ),
                "chosen/p95_ms": chosen.latency_ms["p95"],
                "chosen/memory_mb": chosen.memory_mb,
            }
        )
        run.log_dict({"rows": [asdict(r) for r in report.rows]}, "benchmark.json")
        with TemporaryDirectory() as tmp:
            folder = save_index(
                index,
                article_ids,
                spec_of(chosen),
                Path(tmp) / ARTIFACT_FOLDER,
                extra={
                    "retriever_model_name": retriever["model_name"],
                    "retriever_version": retriever["version"],
                    "benchmark_run_id": run.run_id,
                },
            )
            for name in (INDEX_FILE, META_FILE):
                run.log_artifact(folder / name, ARTIFACT_FOLDER)
        location = f"runs:/{run.run_id}/{ARTIFACT_FOLDER}"
    client = MlflowClient(uri or tracking_uri())
    name, version = retriever["model_name"], retriever["version"]
    client.set_model_version_tag(name, version, INDEX_TAG, location)
    client.set_model_version_tag(name, version, "faiss_index_type", chosen.name)
    logger.info("Saved the index in %s and tagged %s version %s.", location, name, version)
    return location


def write_report(report: IndexReport, path: Path = DEFAULT_REPORT) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(report.to_json(), encoding="utf-8")
    os.replace(tmp, path)


def markdown_table(report: IndexReport) -> str:
    """The results as a Markdown table (for ADR-002 and the eval report)."""
    k = report.config["k"]
    lines = [
        f"| Index | Recall@{k} vs Flat | Recall@{k} (purchases) | p50 ms | p95 ms | p99 ms "
        "| Memory MB | Build s |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in report.rows:
        mark = " **(chosen)**" if r.name == report.chosen else ""
        lines.append(
            f"| {r.name}{mark} | {r.recall_vs_exact:.4f} | {r.recall_vs_purchases:.4f} "
            f"| {r.latency_ms['p50']:.2f} | {r.latency_ms['p95']:.2f} | {r.latency_ms['p99']:.2f} "
            f"| {r.memory_mb:.1f} | {r.build_seconds:.1f} |"
        )
    return "\n".join(lines)


__all__ = [
    "BenchmarkRow",
    "IndexConfig",
    "IndexSpec",
    "benchmark",
    "build_index",
    "choose",
    "load_index",
    "load_index_config",
    "run_benchmark",
    "save_in_mlflow",
]
