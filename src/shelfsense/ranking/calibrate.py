"""Turn the ranker's scores into honest "will buy" probabilities (isotonic calibration).

The ranker (``ranker@staging``) is good at *ordering* a customer's 200 candidates, but
the bandit (later in the project) needs more than an order: it needs a probability,
"this customer buys this article in the coming week: 0.4 %". A score is **calibrated**
when, out of all the rows that got about 0.4 %, about 0.4 % really were bought.

What one run does (data from ``make ranker-dataset``, model from ``make train-ranker``)::

    score           every row of the val and test groups with ranker@staging
    fit             isotonic regression on the val week:  ranker score -> bought (0/1)
    check           the test week, before vs after: reliability diagram, ECE, Brier, log loss
    save            the calibration table as an MLflow run, linked from the ranker's version

1. **Scores.** The ranker's *raw score* (``booster.predict(raw_score=True)``) is used as
   the input, whatever the objective. For the ``binary`` objective the "before"
   probability is its usual output, ``1 / (1 + e^-score)``.
2. **Isotonic regression** finds the best step-shaped, never-decreasing curve from
   score to probability on the val week. "Never decreasing" means a higher score can
   never get a *lower* probability, so the order of the candidates (and so MAP@12) does
   not change. It only learns *how likely* each score really is. The curve is saved as
   two lists of numbers (score points and their probabilities); between two points the
   probability is read off a straight line (``numpy.interp``), so serving needs neither
   scikit-learn nor pickle files.
3. **Platt scaling** (a logistic curve ``1 / (1 + e^-(a * score + b))``, two numbers
   instead of a step curve) is fitted too, only as a comparison row.
4. **Checking** happens on the test week, which neither the ranker nor the curves saw.
   Rows are put into bins of equal size by their predicted probability; in each bin the
   average prediction is compared with how often the article was really bought:

   * **reliability diagram**: one dot per bin, prediction (x) against real rate (y).
     Perfect calibration = every dot on the diagonal.
   * **ECE** (expected calibration error): the average gap between the two, each bin
     weighted by its share of rows. 0 = perfect.
   * **Brier score** (mean squared error of the probability) and **log loss**: the usual
     overall checks; both reward calibration *and* good ordering.

   The spread (``± std``) comes from a *bootstrap*: the test customers are drawn again
   at random with replacement many times and every number is recomputed. A customer's
   200 rows always stay together, because they are not independent of each other.
   Every number is computed for all candidate rows and again for each customer's top 12
   only (the articles that would be shown).

Run it with ``make calibrate-ranker`` or ``shelfsense calibrate-ranker``.
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Final

import lightgbm as lgb
import numpy as np
import polars as pl
import yaml

from shelfsense.baselines import DEFAULT_REPORT_DIR
from shelfsense.data.ingest import peak_memory_mb
from shelfsense.ranking import DEFAULT_CONFIG, RankingError
from shelfsense.ranking.dataset import LABEL, RANKER_FOLDER
from shelfsense.ranking.features import USER_ID
from shelfsense.ranking.train import FeatureSpec

logger = logging.getLogger(__name__)

FloatArray = np.ndarray[Any, np.dtype[np.float64]]
IntArray = np.ndarray[Any, np.dtype[np.int64]]

DEFAULT_REPORT: Final = DEFAULT_REPORT_DIR / "ranker_calibration.json"
DEFAULT_PLOT: Final = DEFAULT_REPORT_DIR / "ranker_reliability.png"
CALIBRATION_FILE: Final = "ranker_calibration.json"
ARTIFACT_FOLDER: Final = "calibration"
# Tag on the ranker's model version that says where its calibration curve is.
CALIBRATION_TAG: Final = "calibration_uri"
METHODS: Final = ("before", "platt", "isotonic")
SPLITS: Final = ("val", "test")
# Probabilities are kept away from exactly 0 and 1, so log loss stays finite.
EPS: Final = 1e-7

# ------------------------------------------------------------------ config


@dataclass(frozen=True)
class CalibrationConfig:
    """The ``calibrate:`` section of ``configs/ranker.yaml`` (+ which model, ``register:``)."""

    fit_split: str = "val"
    eval_split: str = "test"
    bins: int = 20
    equal_width_bins: int = 10
    top_k: int = 12
    bootstrap: int = 200
    seed: int = 0
    min_probability: float = 1e-5
    experiment: str = "ranking"
    model_name: str = "ranker"
    alias: str = "staging"

    def __post_init__(self) -> None:
        if self.fit_split not in SPLITS or self.eval_split not in SPLITS:
            raise RankingError(f"calibrate.fit_split and eval_split must be one of {SPLITS}")
        if self.fit_split == self.eval_split:
            raise RankingError("calibrate.fit_split and eval_split must be different weeks")
        for name in ("bins", "equal_width_bins", "top_k"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise RankingError(f"calibrate.{name} must be a whole number of at least 1")
        if not isinstance(self.bootstrap, int) or self.bootstrap < 0:
            raise RankingError("calibrate.bootstrap must be a whole number (0 = no spread)")
        if not 0.0 <= self.min_probability < 0.5:
            raise RankingError("calibrate.min_probability must be at least 0 and below 0.5")


def load_calibration_config(path: Path = DEFAULT_CONFIG) -> CalibrationConfig:
    """Read the ``calibrate:`` and ``register:`` sections of ``configs/ranker.yaml``."""
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run from the repository root.")
    document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    section = document.get("calibrate")
    register = document.get("register") or {}
    if not isinstance(section, dict) or not isinstance(register, dict):
        raise RankingError(f"{path} needs a 'calibrate:' section (and 'register:' is a mapping)")
    known = {f.name for f in fields(CalibrationConfig)} - {"model_name", "alias"}
    unknown = set(section) - known
    if unknown:
        raise RankingError(f"Unknown calibrate setting(s): {sorted(unknown)}")
    values: dict[str, Any] = dict(section)
    values.update({k: str(v) for k, v in register.items() if k in ("model_name", "alias")})
    return CalibrationConfig(**values)


# ------------------------------------------------------------------ the curves


def sigmoid(x: FloatArray) -> FloatArray:
    """``1 / (1 + e^-x)`` without overflow warnings for very negative scores."""
    out: FloatArray = np.exp(-np.logaddexp(0.0, -x))
    return out


@dataclass(frozen=True)
class IsotonicCurve:
    """A never-decreasing curve from raw score to probability, as two lists of points.

    Between two points the probability is read off a straight line; below the first or
    above the last point it stays at that end's value.
    """

    x: tuple[float, ...]
    y: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.x) != len(self.y) or not self.x:
            raise RankingError("A calibration curve needs the same number (>= 1) of x and y")
        if any(b < a for a, b in zip(self.x, self.x[1:], strict=False)):
            raise RankingError("Calibration curve x values must not decrease")
        if any(b < a for a, b in zip(self.y, self.y[1:], strict=False)):
            raise RankingError("Calibration curve probabilities must not decrease")
        if not all(0.0 <= v <= 1.0 for v in self.y):
            raise RankingError("Calibration curve probabilities must be between 0 and 1")

    @classmethod
    def fit(cls, scores: FloatArray, labels: FloatArray) -> IsotonicCurve:
        """Fit with scikit-learn's isotonic regression (pool adjacent violators)."""
        from sklearn.isotonic import IsotonicRegression

        model = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip")
        model.fit(scores, labels)
        return cls(
            tuple(float(v) for v in model.X_thresholds_),
            tuple(float(v) for v in model.y_thresholds_),
        )

    def predict(self, scores: FloatArray) -> FloatArray:
        out: FloatArray = np.interp(scores, np.asarray(self.x), np.asarray(self.y))
        return out


@dataclass(frozen=True)
class PlattCurve:
    """``1 / (1 + e^-(a * score + b))``: only a comparison, never saved for serving."""

    a: float
    b: float

    @classmethod
    def fit(cls, scores: FloatArray, labels: FloatArray) -> PlattCurve:
        from sklearn.linear_model import LogisticRegression

        model = LogisticRegression(C=math.inf, max_iter=1000)
        model.fit(scores.reshape(-1, 1), labels.astype(np.int64))
        return cls(float(model.coef_[0, 0]), float(model.intercept_[0]))

    def predict(self, scores: FloatArray) -> FloatArray:
        return sigmoid(self.a * scores + self.b)


@dataclass(frozen=True)
class Calibration:
    """What is saved with the ranker (``ranker_calibration.json``) and used by serving."""

    curve: IsotonicCurve
    ranker_name: str
    ranker_version: str
    fit_split: str
    fit_rows: int
    fit_positive_rate: float
    # Probabilities are kept between this and 1 minus this. Isotonic regression gives
    # exactly 0 to the lowest scores if none of them was bought in the fitting week,
    # and "impossible" is never true (it would also make log loss infinite).
    min_probability: float = 1e-5
    method: str = "isotonic"
    # The curve reads LightGBM's raw score: booster.predict(x, raw_score=True).
    input: str = "raw_score"

    def predict(self, scores: FloatArray) -> FloatArray:
        out: FloatArray = np.clip(
            self.curve.predict(scores), self.min_probability, 1.0 - self.min_probability
        )
        return out

    def to_json(self) -> str:
        data = asdict(self)
        data["curve"] = {"x": list(self.curve.x), "y": list(self.curve.y)}
        return json.dumps(data, indent=2) + "\n"

    @classmethod
    def from_json(cls, text: str) -> Calibration:
        data = json.loads(text)
        if data.get("method") != "isotonic" or data.get("input") != "raw_score":
            raise RankingError("Only isotonic calibration of raw scores is supported")
        curve = data.pop("curve")
        return cls(IsotonicCurve(tuple(curve["x"]), tuple(curve["y"])), **data)


# ------------------------------------------------------------------ scoring the groups


@dataclass
class ScoredWeek:
    """Every candidate row of one week: who, raw score, bought or not, shown or not."""

    customer: IntArray  # 0 .. n_customers-1, one number per customer
    score: FloatArray
    label: FloatArray
    top: np.ndarray[Any, np.dtype[np.bool_]]  # in the customer's top_k by score

    @property
    def rows(self) -> int:
        return int(self.score.shape[0])

    @property
    def n_customers(self) -> int:
        return int(self.customer.max()) + 1 if self.rows else 0


def top_mask(
    customer: IntArray, score: FloatArray, tt_rank: np.ndarray[Any, Any], k: int
) -> np.ndarray[Any, np.dtype[np.bool_]]:
    """True for each customer's ``k`` best rows by score (a tie: the retriever's order).

    These are the rows that would be shown, the same top ``k`` as in training.
    """
    order = np.lexsort((tt_rank, -score, customer))
    sorted_customer = customer[order]
    counts = np.bincount(sorted_customer)
    starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
    place = np.arange(len(order)) - starts[sorted_customer]
    mask = np.zeros(len(order), dtype=np.bool_)
    mask[order] = place < k
    return mask


def score_split(
    processed_dir: Path, split: str, booster: lgb.Booster, spec: FeatureSpec, top_k: int
) -> ScoredWeek:
    """Raw ranker score of every candidate row of ``split`` (all buyers of the week).

    Reads one part file at a time, keeping only four small columns per row.
    """
    folder = processed_dir / RANKER_FOLDER / split
    parts = sorted(folder.glob("part-*.parquet"))
    if not parts:
        raise FileNotFoundError(f"No ranker data in {folder}. Run `make ranker-dataset` first.")
    customers, scores, labels, tops = [], [], [], []
    offset = 0
    for path in parts:
        frame = pl.read_parquet(path)
        raw = np.asarray(booster.predict(spec.matrix(frame), raw_score=True), dtype=np.float64)
        codes = frame[USER_ID].rle_id().to_numpy().astype(np.int64)
        if frame[USER_ID].n_unique() != (int(codes.max()) + 1 if len(codes) else 0):
            raise RankingError(f"{path.name}: rows of one customer are not together")
        customers.append(codes + offset)
        offset += int(codes.max()) + 1 if len(codes) else 0
        scores.append(raw)
        labels.append(frame[LABEL].cast(pl.Float64).to_numpy())
        tops.append(top_mask(codes, raw, frame["tt_rank"].to_numpy(), top_k))
        del frame
    week = ScoredWeek(
        np.concatenate(customers),
        np.concatenate(scores),
        np.concatenate(labels),
        np.concatenate(tops),
    )
    logger.info(
        "%s: %s customers, %s rows, %s bought (%.3f %%).",
        split,
        f"{week.n_customers:,}",
        f"{week.rows:,}",
        f"{int(week.label.sum()):,}",
        100 * week.label.mean(),
    )
    return week


# ------------------------------------------------------------------ measuring calibration


def equal_count_bins(p: FloatArray, bins: int) -> IntArray:
    """Bin of each row: the rows sorted by ``p`` and cut into ``bins`` equal-size pieces.

    Equal-*count* bins, because almost every candidate has a tiny probability: with
    equal-*width* bins (0-0.1, 0.1-0.2 ...) nearly all rows would land in the first bin.
    """
    n = len(p)
    out: IntArray = np.empty(n, dtype=np.int64)
    out[np.argsort(p, kind="stable")] = np.arange(n, dtype=np.int64) * bins // max(n, 1)
    return out


def equal_width_bins(p: FloatArray, bins: int) -> IntArray:
    """Bin of each row: 0-1 cut into ``bins`` equal-width pieces (the textbook ECE)."""
    out: IntArray = np.minimum((p * bins).astype(np.int64), bins - 1)
    return out


@dataclass
class CustomerTotals:
    """Per customer (rows) and bin (columns): rows, sum of predictions, sum of labels.

    Every number in the report is built from these totals, so a bootstrap resample is
    just a weighted sum over customers (fast, and a customer's rows stay together).
    """

    count: FloatArray
    sum_p: FloatArray
    sum_y: FloatArray
    sq_error: FloatArray  # per customer: sum of (p - y)^2
    log_loss: FloatArray  # per customer: sum of -(y log p + (1 - y) log(1 - p))

    @classmethod
    def build(
        cls,
        customer: IntArray,
        p: FloatArray,
        y: FloatArray,
        bin_of: IntArray,
        bins: int,
        n_customers: int,
    ) -> CustomerTotals:
        key = customer * bins + bin_of
        size = n_customers * bins

        def per_bin(weights: FloatArray | None) -> FloatArray:
            totals = np.bincount(key, weights=weights, minlength=size)
            return totals.astype(np.float64).reshape(n_customers, bins)

        clipped = np.clip(p, EPS, 1 - EPS)
        loss = -(y * np.log(clipped) + (1 - y) * np.log1p(-clipped))
        return cls(
            count=per_bin(None),
            sum_p=per_bin(p),
            sum_y=per_bin(y),
            sq_error=np.bincount(customer, weights=(p - y) ** 2, minlength=n_customers).astype(
                np.float64
            ),
            log_loss=np.bincount(customer, weights=loss, minlength=n_customers).astype(np.float64),
        )

    def scores(self, w: FloatArray | None = None) -> dict[str, float]:
        """ECE, Brier, log loss, mean prediction and real rate (customers weighted by w)."""
        w = np.ones(self.count.shape[0]) if w is None else w
        count, sum_p, sum_y = w @ self.count, w @ self.sum_p, w @ self.sum_y
        rows = float(count.sum())
        if rows == 0:  # a resample that drew only customers without a row here
            return dict.fromkeys(
                ("ece", "brier", "log_loss", "mean_prediction", "real_rate"), math.nan
            )
        return {
            "ece": float(np.abs(sum_p - sum_y).sum() / rows),
            "brier": float(w @ self.sq_error / rows),
            "log_loss": float(w @ self.log_loss / rows),
            "mean_prediction": float(sum_p.sum() / rows),
            "real_rate": float(sum_y.sum() / rows),
        }

    def reliability(self, w: FloatArray | None = None) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Per bin: rows, mean prediction, real rate (NaN for an empty bin)."""
        w = np.ones(self.count.shape[0]) if w is None else w
        count, sum_p, sum_y = w @ self.count, w @ self.sum_p, w @ self.sum_y
        with np.errstate(invalid="ignore", divide="ignore"):
            return count, sum_p / count, sum_y / count


def resample_weights(n_customers: int, times: int, seed: int) -> list[FloatArray]:
    """Bootstrap: how often each customer is drawn in each resample (with replacement)."""
    rng = np.random.default_rng(seed)
    return [
        np.bincount(rng.integers(0, n_customers, n_customers), minlength=n_customers).astype(
            np.float64
        )
        for _ in range(times)
    ]


def with_spread(value: float, samples: Sequence[float]) -> dict[str, float]:
    """The value on all customers, the bootstrap standard deviation and 95 % interval."""
    if not samples:
        return {"value": value, "std": 0.0, "low": value, "high": value}
    arr = np.asarray(samples)
    arr = arr[~np.isnan(arr)]
    if not len(arr):
        return {"value": value, "std": 0.0, "low": value, "high": value}
    return {
        "value": value,
        "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "low": float(np.quantile(arr, 0.025)),
        "high": float(np.quantile(arr, 0.975)),
    }


@dataclass
class Bin:
    """One dot of the reliability diagram."""

    rows: int
    mean_prediction: float
    real_rate: float
    real_rate_low: float  # bootstrap 95 % interval of the real rate
    real_rate_high: float


def measure(
    week: ScoredWeek,
    p: FloatArray,
    mask: np.ndarray[Any, np.dtype[np.bool_]] | None,
    config: CalibrationConfig,
    weights: Sequence[FloatArray],
) -> tuple[dict[str, dict[str, float]], list[Bin]]:
    """All scores (with bootstrap spread) and the reliability bins for one set of rows."""
    customer, y = week.customer, week.label
    if mask is not None:
        customer, y, p = customer[mask], y[mask], p[mask]
    n = week.n_customers  # every customer keeps a slot, even with no row in ``mask``
    main = CustomerTotals.build(customer, p, y, equal_count_bins(p, config.bins), config.bins, n)
    width = CustomerTotals.build(
        customer, p, y, equal_width_bins(p, config.equal_width_bins), config.equal_width_bins, n
    )

    full = main.scores()
    full["ece_equal_width"] = width.scores()["ece"]
    samples: dict[str, list[float]] = {name: [] for name in full}
    rates = []
    for w in weights:
        one = main.scores(w)
        one["ece_equal_width"] = width.scores(w)["ece"]
        for name, value in one.items():
            samples[name].append(value)
        rates.append(main.reliability(w)[2])
    scores = {name: with_spread(full[name], samples[name]) for name in full}

    count, mean_p, rate = main.reliability()
    if rates:
        low, high = np.nanquantile(np.vstack(rates), [0.025, 0.975], axis=0)
    else:
        low, high = rate, rate
    bins = [
        Bin(int(c), float(m), float(r), float(lo), float(hi))
        for c, m, r, lo, hi in zip(count, mean_p, rate, low, high, strict=True)
        if c > 0
    ]
    return scores, bins


# ------------------------------------------------------------------ the whole run


@dataclass
class CalibrationReport:
    """Everything a run produced, saved as JSON (numbers only, no customer or article ids)."""

    ranker: dict[str, str]
    config: dict[str, Any]
    fit: dict[str, Any]
    platt: dict[str, float]
    isotonic_points: int
    # split -> rows ("all" | "top_k") -> method -> metric -> {value, std, low, high}
    scores: dict[str, dict[str, dict[str, dict[str, dict[str, float]]]]]
    # split -> rows -> method -> reliability bins
    reliability: dict[str, dict[str, dict[str, list[Bin]]]]
    rows: dict[str, dict[str, int]] = field(default_factory=dict)
    calibration_uri: str | None = None
    seconds: float = 0.0
    peak_memory_mb: float = 0.0

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2) + "\n"


def run_calibration(
    processed_dir: Path,
    booster: lgb.Booster,
    spec: FeatureSpec,
    ranker: Mapping[str, str],
    config: CalibrationConfig | None = None,
) -> tuple[CalibrationReport, Calibration]:
    """Fit isotonic (and Platt, for comparison) on one week; measure both weeks."""
    config = config or CalibrationConfig()
    start = time.perf_counter()
    weeks = {
        split: score_split(processed_dir, split, booster, spec, config.top_k)
        for split in (config.fit_split, config.eval_split)
    }
    fit = weeks[config.fit_split]
    if fit.label.min() == fit.label.max():
        raise RankingError(f"{config.fit_split}: every label is the same, nothing to calibrate")
    logger.info("Fitting isotonic and Platt curves on %s rows ...", f"{fit.rows:,}")
    isotonic = IsotonicCurve.fit(fit.score, fit.label)
    platt = PlattCurve.fit(fit.score, fit.label)
    calibration = Calibration(
        curve=isotonic,
        ranker_name=str(ranker.get("model_name", config.model_name)),
        ranker_version=str(ranker.get("version", "")),
        fit_split=config.fit_split,
        fit_rows=fit.rows,
        fit_positive_rate=float(fit.label.mean()),
        min_probability=config.min_probability,
    )
    logger.info(
        "Isotonic curve: %d points. Platt: a = %.4f, b = %.4f.",
        len(isotonic.x),
        platt.a,
        platt.b,
    )

    scores: dict[str, Any] = {}
    reliability: dict[str, Any] = {}
    rows: dict[str, dict[str, int]] = {}
    for split, week in weeks.items():
        weights = resample_weights(week.n_customers, config.bootstrap, config.seed)
        predictions = {
            "before": sigmoid(week.score),
            "platt": platt.predict(week.score),
            "isotonic": calibration.predict(week.score),
        }
        subsets = {"all": None, f"top_{config.top_k}": week.top}
        scores[split], reliability[split] = {}, {}
        rows[split] = {"customers": week.n_customers, "all": week.rows, "top": int(week.top.sum())}
        for subset, mask in subsets.items():
            scores[split][subset], reliability[split][subset] = {}, {}
            for method, p in predictions.items():
                s, b = measure(week, p, mask, config, weights)
                scores[split][subset][method] = s
                reliability[split][subset][method] = b
        logger.info("%s scored (%d bootstrap resamples).", split, config.bootstrap)

    report = CalibrationReport(
        ranker={k: str(v) for k, v in ranker.items()},
        config=asdict(config),
        fit={
            "split": config.fit_split,
            "rows": fit.rows,
            "customers": fit.n_customers,
            "positive_rate": float(fit.label.mean()),
        },
        platt={"a": platt.a, "b": platt.b},
        isotonic_points=len(isotonic.x),
        scores=scores,
        reliability=reliability,
        rows=rows,
        seconds=round(time.perf_counter() - start, 1),
        peak_memory_mb=round(peak_memory_mb()),
    )
    return report, calibration


# ------------------------------------------------------------------ reliability diagram


STYLE: Final = {
    # method: (label, marker, face colour, edge colour)
    "before": ("Before (raw ranker)", "o", "white", "#888888"),
    "platt": ("Platt (comparison)", "s", "#bbbbbb", "#bbbbbb"),
    "isotonic": ("Isotonic (saved)", "o", "black", "black"),
}


def plot_reliability(
    report: CalibrationReport,
    path: Path = DEFAULT_PLOT,
    split: str | None = None,
    note: str = "",
) -> Path:
    """Reliability diagram of the check week: all candidates (left), top k (right).

    ``note`` is printed under the charts (for example to mark made-up data).
    """
    # Draw to a file, never to a screen (Colab sets MPLBACKEND to its own inline backend).
    os.environ["MPLBACKEND"] = "Agg"
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    split = split or str(report.config["eval_split"])
    panels = report.reliability[split]
    family = (
        "Poppins"
        if any(f.name == "Poppins" for f in font_manager.fontManager.ttflist)
        else "DejaVu Sans"
    )
    with plt.rc_context({"font.family": family, "font.size": 9}):
        fig, axes = plt.subplots(1, len(panels), figsize=(9, 4.4), dpi=150)
        for ax, (subset, methods) in zip(np.atleast_1d(axes), panels.items(), strict=True):
            values = [
                v
                for bins in methods.values()
                for b in bins
                for v in (b.mean_prediction, b.real_rate)
                if v > 0
            ]
            lo, hi = min(values) / 1.5, min(1.0, max(values) * 1.5)
            ax.plot([lo, hi], [lo, hi], color="#888888", lw=1, ls="--", zorder=1)
            ax.text(hi / 1.2, hi / 1.2, "perfect", color="#888888", ha="right", va="bottom")
            for method, bins in methods.items():
                label, marker, face, edge = STYLE[method]
                shown = [b for b in bins if b.real_rate > 0 and b.mean_prediction > 0]
                x = [b.mean_prediction for b in shown]
                y = [b.real_rate for b in shown]
                err = [
                    [max(b.real_rate - b.real_rate_low, 0.0) for b in shown],
                    [max(b.real_rate_high - b.real_rate, 0.0) for b in shown],
                ]
                ax.errorbar(
                    x,
                    y,
                    yerr=err,
                    fmt=marker,
                    ms=5,
                    mfc=face,
                    mec=edge,
                    ecolor="#cccccc",
                    elinewidth=0.8,
                    lw=1,
                    color=edge,
                    label=label,
                    zorder=3 if method == "isotonic" else 2,
                )
            ax.set_xscale("log")
            ax.set_yscale("log")
            # Powers of ten (plus 2 and 5 on a narrow range), written as percentages.
            subs = (1.0,) if hi / lo > 100 else (1.0, 2.0, 5.0)
            for axis in (ax.xaxis, ax.yaxis):
                axis.set_major_locator(LogLocator(base=10, subs=subs))
                axis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:g} %"))
                axis.set_minor_formatter(NullFormatter())
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.set_aspect("equal")
            nice = "every candidate" if subset == "all" else subset.replace("_", " ")
            ece = report.scores[split][subset]
            ax.set_title(
                f"{split} week, {nice}\nECE before {ece['before']['ece']['value']:.5f}, "
                f"isotonic {ece['isotonic']['ece']['value']:.5f}",
                loc="left",
            )
            ax.set_xlabel("Predicted probability of buying (bin average)")
            ax.set_ylabel("Real share bought")
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        np.atleast_1d(axes)[0].legend(frameon=False, loc="upper left")
        if note:
            fig.text(0.01, 0.01, note, ha="left", va="bottom", color="#888888")
        fig.tight_layout(rect=(0, 0.04 if note else 0, 1, 1))
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
        plt.close(fig)
    return path


# ------------------------------------------------------------------ MLflow


def load_ranker(
    uri: str | None = None, model_name: str = "ranker", alias: str = "staging"
) -> tuple[lgb.Booster, FeatureSpec, dict[str, str]]:
    """``models:/<model_name>@<alias>``, its feature spec and its version details."""
    import mlflow

    from shelfsense.ranking.train import load_registered
    from shelfsense.tracking import tracking_uri

    mlflow.set_tracking_uri(uri or tracking_uri())
    version = _version(model_name, alias)
    booster, spec = load_registered(uri, model_name, alias)
    details = {
        "model_name": model_name,
        "alias": alias,
        "version": str(version.version),
        "variant": str(version.tags.get("variant", "")),
        "retriever_version": str(version.tags.get("retriever_version", "")),
    }
    return booster, spec, details


def _version(model_name: str, alias: str) -> Any:
    """The registered model version behind ``<model_name>@<alias>``, or a clear error."""
    from mlflow.exceptions import MlflowException
    from mlflow.tracking import MlflowClient

    try:
        return MlflowClient().get_model_version_by_alias(model_name, alias)
    except MlflowException as error:
        raise RankingError(
            f"No {model_name}@{alias} in MLflow. Run `make train-ranker` first."
        ) from error


def save_in_mlflow(
    report: CalibrationReport,
    calibration: Calibration,
    config: CalibrationConfig,
    processed_dir: Path,
    plot: Path | None = None,
    config_files: Sequence[Path] = (),
    uri: str | None = None,
) -> str:
    """Log the run with the curve in ``calibration/``; tag the ranker's version with it."""
    from mlflow.tracking import MlflowClient

    from shelfsense.tracking import metric_name, start_run, tracking_uri

    name, version = calibration.ranker_name, calibration.ranker_version
    with start_run(
        config.experiment,
        run_name=f"ranker-calibration-v{version}",
        params={"model": "ranker-calibration", "ranker": report.ranker, "calibrate": report.config},
        processed_dir=processed_dir,
        config_files=config_files,
        tags={"model": "ranker-calibration", "ranker_version": version},
        uri=uri,
    ) as run:
        metrics = {}
        for split, subsets in report.scores.items():
            for subset, methods in subsets.items():
                for method, values in methods.items():
                    for metric, spread in values.items():
                        key = f"{split}/{subset}/{method}/{metric}"
                        metrics[metric_name(key)] = spread["value"]
        run.log_metrics(metrics)
        run.log_metrics({"isotonic_points": report.isotonic_points})
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / ARTIFACT_FOLDER
            folder.mkdir()
            (folder / CALIBRATION_FILE).write_text(calibration.to_json(), encoding="utf-8")
            run.log_artifact(folder / CALIBRATION_FILE, ARTIFACT_FOLDER)
        if plot is not None and plot.is_file():
            run.log_artifact(plot, ARTIFACT_FOLDER)
        location = f"runs:/{run.run_id}/{ARTIFACT_FOLDER}/{CALIBRATION_FILE}"
    client = MlflowClient(uri or tracking_uri())
    client.set_model_version_tag(name, version, CALIBRATION_TAG, location)
    split = config.eval_split
    for method in ("before", "isotonic"):
        ece = report.scores[split]["all"][method]["ece"]["value"]
        client.set_model_version_tag(name, version, f"{split}_ece_{method}", f"{ece:.6f}")
    logger.info("Saved the calibration in %s and tagged %s version %s.", location, name, version)
    return location


def load_calibration(
    uri: str | None = None, model_name: str = "ranker", alias: str = "staging"
) -> Calibration:
    """The calibration saved for ``models:/<model_name>@<alias>`` (what serving will use).

    Fails if that version has none, or if it was fitted for another version.
    """
    import mlflow

    from shelfsense.tracking import tracking_uri

    mlflow.set_tracking_uri(uri or tracking_uri())
    version = _version(model_name, alias)
    location = version.tags.get(CALIBRATION_TAG)
    if not location:
        raise RankingError(f"{model_name}@{alias} has no calibration. Run `make calibrate-ranker`.")
    with TemporaryDirectory() as tmp:
        local = Path(mlflow.artifacts.download_artifacts(location, dst_path=tmp))
        calibration = Calibration.from_json(local.read_text(encoding="utf-8"))
    if calibration.ranker_version != str(version.version):
        raise RankingError(
            f"Calibration was fitted for {model_name} version {calibration.ranker_version}, "
            f"but {alias} is version {version.version}. Run `make calibrate-ranker` again."
        )
    return calibration


# ------------------------------------------------------------------ report


def write_report(report: CalibrationReport, path: Path = DEFAULT_REPORT) -> None:
    """Save the report as JSON (written to a temporary file first, then renamed)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(report.to_json(), encoding="utf-8")
    os.replace(tmp, path)


def log_summary(report: CalibrationReport) -> None:
    """Print the before/after table (value ± bootstrap std) to the log."""
    shown = ("ece", "ece_equal_width", "brier", "log_loss", "mean_prediction", "real_rate")
    for split, subsets in report.scores.items():
        note = " (fitted here, in-sample)" if split == report.fit["split"] else ""
        for subset, methods in subsets.items():
            logger.info("%s, %s rows%s:", split, subset, note)
            for method, values in methods.items():
                parts = [f"{m} {values[m]['value']:.6f} ± {values[m]['std']:.6f}" for m in shown]
                logger.info("  %-9s %s", method, "  ".join(parts))
    logger.info("Done in %.1f s, peak memory %.0f MB.", report.seconds, report.peak_memory_mb)


__all__ = [
    "Calibration",
    "CalibrationConfig",
    "IsotonicCurve",
    "PlattCurve",
    "load_calibration",
    "load_calibration_config",
    "run_calibration",
]
