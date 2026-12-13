"""Tests for the ranker feature ablation (shelfsense.ranking.ablation).

They reuse the made-up sample and tiny ranker data of test_ranker_train.py. The scores
mean nothing here; the tests check the mechanics: every feature is in exactly one
group, the baseline is the same model as `make train-ranker` trains, the deltas are
paired by seed, only the chosen settings are scored on test, the reduced setting drops
what did not help, and --resume does not train a finished setting again.
"""

from __future__ import annotations

import dataclasses
import json
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
from mlflow.tracking import MlflowClient
from typer.testing import CliRunner

from shelfsense.cli import app
from shelfsense.data import features as feat
from shelfsense.ranking import RankingError
from shelfsense.ranking import ablation as ra
from shelfsense.ranking import dataset as rd
from shelfsense.ranking import train as rt
from shelfsense.retrieval import train as tr
from shelfsense.retrieval.model import ModelConfig, TwoTowerModel

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE = REPO_ROOT / "tests" / "fixtures" / "hm_sample"
# Tiny trees so a few rounds run in well under a second on the sample.
TINY: dict[str, Any] = {
    "learning_rate": 0.1,
    "num_leaves": 4,
    "min_data_in_leaf": 2,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "deterministic": True,
    "force_row_wise": True,
    "num_threads": 1,
}
REPO_ABLATION = REPO_ROOT / "configs" / "ablation_ranker.yaml"
SETTINGS = rt.TrainConfig(
    variants=(rt.Variant("lambdarank"), rt.Variant("binary", "binary")),
    seeds=(0, 1),
    max_rounds=6,
    patience=3,
    params=TINY,
)
# The 39 features of the real H&M ranker data (Task 25 run), in their order.
REAL_FEATURES = [
    "tt_score", "tt_rank", "aff_match", "price_delta", "price_ratio", "user_item_units",
    "days_since_user_item_purchase", "age_bucket", "has_history", "days_since_last_purchase",
    "days_since_first_purchase", "n_purchase_days", "n_units", "n_units_7d", "n_units_28d",
    "avg_price", "online_share", "aff_garment_upper_body", "aff_garment_lower_body",
    "aff_garment_full_body", "aff_accessories", "aff_underwear", "aff_shoes", "aff_swimwear",
    "aff_socks_tights", "aff_nightwear", "aff_other", "product_group_name",
    "product_type_name", "colour_group_name", "affinity_group", "has_sales", "median_price",
    "price_bucket", "units_7d", "units_28d", "units_total", "days_since_first_sale",
    "days_since_last_sale",
]  # fmt: skip


@pytest.fixture(scope="module")
def processed(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """The sample run through `data`, `features` and the ranker dataset (10 candidates)."""
    folder = tmp_path_factory.mktemp("sample") / "processed"
    config = str(REPO_ROOT / "configs/data.yaml")
    runner = CliRunner()
    for args in (
        ["data", "--raw-dir", str(SAMPLE), "--processed-dir", str(folder)],
        ["features", "--processed-dir", str(folder)],
    ):
        result = runner.invoke(app, [*args, "--config", config])
        assert result.exit_code == 0, result.output
    settings = tr.TrainConfig(train_weeks=2, seeds=(0,), device="cpu")
    encoder = tr.build_train_data(folder, feat.FeatureConfig(), settings).encoder
    torch.manual_seed(0)
    model = TwoTowerModel(
        encoder.users.spec,
        encoder.items.spec,
        ModelConfig(output_dim=8, id_embedding_dim=4, categorical_embedding_dim=4),
    )
    dataset = rd.DatasetConfig(n_candidates=10, customers_per_chunk=7, device="cpu")
    rd.build_dataset(folder, model, encoder, dataset, {"model_name": "retriever", "version": "1"})
    yield folder


def small_config(**changes: Any) -> ra.AblationConfig:
    """Three groups only, so the sample run stays quick."""
    config = ra.AblationConfig(
        groups={
            "retriever": ("tt_score", "tt_rank"),
            "repeat_purchase": ("user_item_units", "days_since_user_item_purchase"),
            "rest": ("*",),
        },
        extra={"no_price_ratio": ("price_ratio",)},
    )
    return dataclasses.replace(config, **changes)


# ------------------------------------------------------------------ config + groups


def test_repo_config_covers_every_real_feature_once() -> None:
    config = ra.load_ablation_config(REPO_ABLATION)
    groups = ra.resolve_groups(config.groups, REAL_FEATURES)
    flat = [f for members in groups.values() for f in members]
    assert sorted(flat) == sorted(REAL_FEATURES)
    # aff_match is named exactly, so the "aff_*" pattern doesn't take it.
    assert groups["category_match"] == ("aff_match",)
    assert "aff_match" not in groups["customer_affinity"]
    assert len(groups["customer_affinity"]) == 10
    settings = ra.build_settings(config, REAL_FEATURES)
    assert settings[0] == ra.Setting("baseline", "baseline", ())
    assert len(settings) == 1 + len(config.groups) + len(config.extra)
    assert config.variant == "binary"
    assert set(config.test_settings) == {"baseline", "reduced"}


def test_repo_config_covers_the_sample_features(processed: Path) -> None:
    features = rt.read_dataset_summary(processed)["features"]
    groups = ra.resolve_groups(ra.load_ablation_config(REPO_ABLATION).groups, features)
    assert sum(len(m) for m in groups.values()) == len(features)


@pytest.mark.parametrize(
    ("groups", "message"),
    [
        ({"a": ["tt_score", "nope"], "b": ["*"]}, "no feature 'nope'"),
        ({"a": ["tt_score"], "b": ["tt_score", "*"]}, "in groups"),
        ({"a": ["tt_score"]}, "in no ablation group"),
        ({"a": ["*"], "b": ["zz_*"]}, "match no feature"),
    ],
)
def test_bad_groups_are_rejected(groups: dict[str, list[str]], message: str) -> None:
    with pytest.raises(RankingError, match=message):
        ra.resolve_groups(groups, REAL_FEATURES)


def test_extras_take_groups_or_features_in_feature_order() -> None:
    config = small_config(extra={"mix": ("price_ratio", "retriever")})
    settings = {s.name: s for s in ra.build_settings(config, REAL_FEATURES)}
    assert settings["mix"].drop == ("tt_score", "tt_rank", "price_ratio")
    with pytest.raises(RankingError, match="neither a group nor a feature"):
        ra.build_settings(small_config(extra={"x": ("nope",)}), REAL_FEATURES)


def test_a_setting_must_keep_a_feature() -> None:
    with pytest.raises(RankingError, match="no features"):
        ra.build_settings(ra.AblationConfig(groups={"all": ("*",)}), REAL_FEATURES)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("groups: {}\n", "at least one group"),
        ("groups: {a: []}\n", "non-empty"),
        ("groups: {a: [x]}\nextra: {a: [y]}\n", "different"),
        ("groups: {baseline: [x]}\n", "reserved"),
        ("groups: {a: [x]}\ntest_settings: [b]\n", "unknown setting"),
        ("groups: {a: [x]}\nreduced: maybe\n", "true or false"),
        ("groups: {a: x}\n", "list of features"),
        ("groups: {a: [x]}\ncolour: red\n", "Unknown"),
    ],
)
def test_bad_config_is_rejected(tmp_path: Path, text: str, message: str) -> None:
    path = tmp_path / "ablation.yaml"
    path.write_text(text)
    with pytest.raises(RankingError, match=message):
        ra.load_ablation_config(path)


# ------------------------------------------------------------------ deltas + verdicts


def seed_result(seed: int, value: float) -> rt.SeedResult:
    return rt.SeedResult("binary", seed, 1, 1, [0.0], 0.0, val={"map@12": value})


def test_deltas_are_paired_by_seed() -> None:
    base = [seed_result(0, 0.10), seed_result(1, 0.20)]
    runs = [seed_result(1, 0.19), seed_result(0, 0.09)]  # order must not matter
    mean, std = ra.paired_delta(runs, base, "map@12", "val") or [0.0, 0.0]
    assert mean == pytest.approx(-0.01)
    assert std == pytest.approx(0.0, abs=1e-12)  # the seed-to-seed swing cancels out
    assert ra.paired_delta(runs, base, "map@12", "test") is None


def test_verdict_uses_the_noise_band() -> None:
    assert ra.verdict(-0.002, 0.001) == ra.HELPS
    assert ra.verdict(-0.001, 0.001) == ra.NO_EFFECT  # on the edge: no clear effect
    assert ra.verdict(0.0005, 0.001) == ra.NO_EFFECT
    assert ra.verdict(0.002, 0.001) == ra.REMOVING_HELPS


def test_reduced_drops_everything_that_did_not_help() -> None:
    def item(name: str, kind: str, drop: list[str], verdict: str | None) -> ra.SettingResult:
        return ra.SettingResult(name, kind, drop, 1, [], verdict=verdict)

    results = [
        item("baseline", "baseline", [], None),
        item("retriever", "group", ["tt_score", "tt_rank"], ra.HELPS),
        item("price", "group", ["price_ratio", "price_delta"], ra.NO_EFFECT),
        item("one", "extra", ["has_sales"], ra.REMOVING_HELPS),
        item("old", "reduced", ["tt_score"], ra.NO_EFFECT),  # never counted
    ]
    assert ra.reduced_drop(results, REAL_FEATURES) == ("price_delta", "price_ratio", "has_sales")


# ------------------------------------------------------------------ the whole run


@pytest.fixture(scope="module")
def ablation(processed: Path) -> ra.AblationReport:
    return ra.run_ablation(processed, SETTINGS, small_config())


def test_baseline_is_the_same_model_as_train_ranker(
    processed: Path,
    ablation: ra.AblationReport,
) -> None:
    trained, _, _ = rt.run_training(
        processed, dataclasses.replace(SETTINGS, variants=(rt.Variant("binary", "binary"),))
    )
    base = ablation.result("baseline")
    assert base is not None
    for mine, theirs in zip(base.runs, trained.runs, strict=True):
        assert mine.history == theirs.history
        assert mine.val == pytest.approx(theirs.val)
        assert mine.test == pytest.approx(theirs.test)


def test_every_setting_is_trained_with_every_seed(ablation: ra.AblationReport) -> None:
    names = [s.name for s in ablation.settings]
    assert names[:5] == ["baseline", "retriever", "repeat_purchase", "rest", "no_price_ratio"]
    assert ablation.noise == ablation.settings[0].val["map@12"][1]
    for item in ablation.settings:
        assert [r.seed for r in item.runs] == [0, 1]
        assert item.n_features == len(ablation.features) - len(item.drop)
        for run in item.runs:
            kept = [f for f in ablation.features if f not in item.drop]
            assert list(run.importance) == kept  # the model never saw the dropped ones
        # Test only for the baseline and the reduced setting.
        assert (item.test is not None) == (item.name in ("baseline", "reduced"))
        if item.name != "baseline":
            assert item.delta is not None
            assert item.verdict in (ra.HELPS, ra.NO_EFFECT, ra.REMOVING_HELPS)
    expected = ra.reduced_drop(ablation.settings, ablation.features)
    reduced = ablation.result("reduced")
    if expected:
        assert reduced is not None
        assert tuple(reduced.drop) == expected
    else:
        assert reduced is None
    assert set(ablation.retriever_order) == {"val", "test"}


def test_report_round_trips_through_json(ablation: ra.AblationReport, tmp_path: Path) -> None:
    path = tmp_path / "ablation.json"
    ra.write_report(ablation, path)
    again = ra.read_report(path)
    assert again.to_json() == ablation.to_json()


def test_resume_trains_nothing_twice(
    processed: Path,
    ablation: ra.AblationReport,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_training(*args: object, **kwargs: object) -> None:
        raise AssertionError("a finished setting was trained again")

    monkeypatch.setattr(ra, "_train_setting", no_training)
    again = ra.run_ablation(processed, SETTINGS, small_config(), previous=ablation)
    assert [s.name for s in again.settings] == [s.name for s in ablation.settings]


def test_resume_finishes_a_half_done_run(
    processed: Path,
    ablation: ra.AblationReport,
) -> None:
    half = dataclasses.replace(ablation, settings=ablation.settings[:2])
    again = ra.run_ablation(processed, SETTINGS, small_config(), previous=half)
    assert [s.name for s in again.settings] == [s.name for s in ablation.settings]
    assert again.settings[3].val["map@12"] == pytest.approx(ablation.settings[3].val["map@12"])


def test_resume_refuses_other_settings(
    processed: Path,
    ablation: ra.AblationReport,
) -> None:
    with pytest.raises(RankingError, match="other settings"):
        ra.run_ablation(processed, SETTINGS, small_config(reduced=False), previous=ablation)


def test_variant_must_exist(processed: Path) -> None:
    with pytest.raises(RankingError, match=r"not in train\.variants"):
        ra.run_ablation(processed, SETTINGS, small_config(variant="nope"))


def test_ablation_chart(ablation: ra.AblationReport, tmp_path: Path) -> None:
    path = ra.plot_ablation(ablation, tmp_path / "chart.png")
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


# ------------------------------------------------------------------ the whole command


def test_cli_logs_every_model_and_registers_nothing(
    processed: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    copy = tmp_path / "processed"
    shutil.copytree(processed, copy)
    config = tmp_path / "ranker.yaml"
    config.write_text(
        "train:\n"
        "  variants:\n    - {name: binary, objective: binary}\n"
        "  seeds: [0, 1]\n  max_rounds: 4\n  patience: 2\n"
        f"  params: {json.dumps(TINY)}\n"
    )
    ablation_config = tmp_path / "ablation.yaml"
    ablation_config.write_text(
        "groups:\n  retriever: [tt_score, tt_rank]\n  rest: ['*']\n"
        "reduced: false\ntest_settings: [baseline]\nexperiment: ranking-ablation\n"
    )
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    client = MlflowClient(uri)
    client.create_experiment("ranking-ablation", artifact_location=(tmp_path / "a").as_uri())
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.chdir(REPO_ROOT)
    report, plot = tmp_path / "ablation.json", tmp_path / "ablation.png"
    args = [
        "ablate-ranker",
        "--processed-dir",
        str(copy),
        "--config",
        str(config),
        "--ablation-config",
        str(ablation_config),
        "--report",
        str(report),
        "--plot",
        str(plot),
    ]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    saved = json.loads(report.read_text())
    assert [s["name"] for s in saved["settings"]] == ["baseline", "retriever", "rest"]
    assert plot.is_file()
    experiment = client.get_experiment_by_name("ranking-ablation")
    assert experiment is not None
    runs = client.search_runs([experiment.experiment_id])
    assert len(runs) == 6
    tests = [r for r in runs if "test/map_at_12" in r.data.metrics]
    assert {r.data.tags["setting"] for r in tests} == {"baseline"}
    assert client.search_registered_models() == []

    # --resume with the finished report: nothing new is logged.
    result = CliRunner().invoke(app, [*args, "--resume"])
    assert result.exit_code == 0, result.output
    assert len(client.search_runs([experiment.experiment_id])) == 6
