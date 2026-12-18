"""Tests for the two-tower retrieval model (src/shelfsense/retrieval/model.py)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from shelfsense.retrieval import RetrievalError
from shelfsense.retrieval.model import (
    UNKNOWN,
    ModelConfig,
    Tower,
    TowerInput,
    TowerSpec,
    TwoTowerModel,
    count_parameters,
    in_batch_softmax_loss,
    load_model_config,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

# Small, made-up sizes: 50 customers with 2 category columns (age bucket, club status)
# and 3 numbers; 40 articles with 3 category columns and 2 numbers.
USER_SPEC = TowerSpec(n_ids=50, categorical_sizes=(9, 4), n_dense=3)
ITEM_SPEC = TowerSpec(n_ids=40, categorical_sizes=(12, 20, 11), n_dense=2)
CONFIG = ModelConfig(output_dim=16, id_embedding_dim=8, categorical_embedding_dim=4)


def make_batch(spec: TowerSpec, size: int, seed: int = 0) -> TowerInput:
    """A random but valid batch for ``spec``."""
    generator = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, spec.n_ids + 1, (size,), generator=generator)
    categorical = (
        torch.stack(
            [
                torch.randint(0, vocab, (size,), generator=generator)
                for vocab in spec.categorical_sizes
            ],
            dim=1,
        )
        if spec.categorical_sizes
        else torch.zeros((size, 0), dtype=torch.long)
    )
    dense = torch.rand((size, spec.n_dense), generator=generator)
    return TowerInput(ids=ids, categorical=categorical, dense=dense)


def make_model(config: ModelConfig = CONFIG, seed: int = 0) -> TwoTowerModel:
    torch.manual_seed(seed)
    return TwoTowerModel(USER_SPEC, ITEM_SPEC, config)


# ------------------------------------------------------------------ shapes


@pytest.mark.parametrize("batch_size", [1, 7, 32])
def test_tower_output_shape_and_unit_length(batch_size: int) -> None:
    model = make_model().eval()
    users = model.user_vectors(make_batch(USER_SPEC, batch_size))
    items = model.item_vectors(make_batch(ITEM_SPEC, batch_size))

    assert users.shape == (batch_size, CONFIG.output_dim)
    assert items.shape == (batch_size, CONFIG.output_dim)
    torch.testing.assert_close(users.norm(dim=1), torch.ones(batch_size))
    torch.testing.assert_close(items.norm(dim=1), torch.ones(batch_size))


def test_scores_are_users_by_items_and_bounded_by_temperature() -> None:
    model = make_model().eval()
    scores = model(make_batch(USER_SPEC, 5), make_batch(ITEM_SPEC, 9))

    assert scores.shape == (5, 9)
    # Cosine similarity is in [-1, 1], so score = cosine / temperature is in [-1/T, 1/T].
    limit = 1.0 / CONFIG.temperature + 1e-4
    assert scores.abs().max().item() <= limit


def test_scores_equal_dot_product_of_tower_outputs() -> None:
    model = make_model().eval()
    users, items = make_batch(USER_SPEC, 4), make_batch(ITEM_SPEC, 6)
    expected = model.user_vectors(users) @ model.item_vectors(items).T / CONFIG.temperature
    torch.testing.assert_close(model(users, items), expected)


def test_tower_without_ids_works_from_features_alone() -> None:
    spec = TowerSpec(n_ids=0, categorical_sizes=(5,), n_dense=2)
    tower = Tower(spec, CONFIG).eval()
    out = tower(make_batch(TowerSpec(n_ids=1, categorical_sizes=(5,), n_dense=2), 3))
    assert tower.id_embedding is None
    assert out.shape == (3, CONFIG.output_dim)


def test_tower_with_only_ids() -> None:
    spec = TowerSpec(n_ids=10)
    tower = Tower(spec, CONFIG).eval()
    out = tower(make_batch(spec, 4))
    assert out.shape == (4, CONFIG.output_dim)


def test_more_hidden_layers_change_parameter_count_not_output_shape() -> None:
    deep = ModelConfig(output_dim=16, hidden_dims=(64, 32))
    shallow = ModelConfig(output_dim=16, hidden_dims=(64,))
    torch.manual_seed(0)
    deep_tower, shallow_tower = Tower(USER_SPEC, deep), Tower(USER_SPEC, shallow)
    batch = make_batch(USER_SPEC, 3)
    assert deep_tower.eval()(batch).shape == shallow_tower.eval()(batch).shape == (3, 16)
    assert count_parameters(deep_tower) != count_parameters(shallow_tower)


# ------------------------------------------------------------------ unknown ids, dropout


def test_unknown_id_still_gets_a_vector() -> None:
    model = make_model().eval()
    batch = make_batch(ITEM_SPEC, 3)
    unknown = TowerInput(torch.full((3,), UNKNOWN), batch.categorical, batch.dense)
    vectors = model.item_vectors(unknown)
    assert torch.isfinite(vectors).all()
    torch.testing.assert_close(vectors.norm(dim=1), torch.ones(3))


def test_eval_mode_is_deterministic() -> None:
    model = make_model().eval()
    batch = make_batch(USER_SPEC, 8)
    torch.testing.assert_close(model.user_vectors(batch), model.user_vectors(batch))


def test_id_dropout_only_hides_ids_while_training() -> None:
    config = ModelConfig(output_dim=8, hidden_dims=(8,), dropout=0.0, id_dropout=0.99)
    spec = TowerSpec(n_ids=20)
    torch.manual_seed(0)
    tower = Tower(spec, config)
    ids = torch.arange(1, 21)
    batch = TowerInput(ids, torch.zeros((20, 0), dtype=torch.long), torch.zeros((20, 0)))
    unknown = TowerInput(torch.zeros(20, dtype=torch.long), batch.categorical, batch.dense)

    tower.train()
    torch.manual_seed(1)
    trained = tower(batch)
    tower.eval()
    # With 99% id dropout almost every row looks like the unknown id while training ...
    same_as_unknown = torch.isclose(trained, tower(unknown), atol=1e-6).all(dim=1)
    assert same_as_unknown.float().mean().item() > 0.9
    # ... but in eval mode real ids are always used, so rows differ from each other.
    assert not torch.allclose(tower(batch)[0], tower(batch)[1])


# ------------------------------------------------------------------ input checks


def test_wrong_shapes_give_a_clear_error() -> None:
    tower = Tower(USER_SPEC, CONFIG)
    good = make_batch(USER_SPEC, 4)
    bad_dense = TowerInput(good.ids, good.categorical, torch.zeros((4, 5)))
    bad_cat = TowerInput(good.ids, good.categorical[:, :1], good.dense)
    with pytest.raises(RetrievalError, match="dense must have shape"):
        tower(bad_dense)
    with pytest.raises(RetrievalError, match="categorical must have shape"):
        tower(bad_cat)


def test_out_of_range_ids_and_categories_are_rejected() -> None:
    tower = Tower(USER_SPEC, CONFIG)
    good = make_batch(USER_SPEC, 4)
    too_big_id = TowerInput(torch.full((4,), USER_SPEC.n_ids + 1), good.categorical, good.dense)
    bad_cat = good.categorical.clone()
    bad_cat[0, 1] = USER_SPEC.categorical_sizes[1]
    with pytest.raises(RetrievalError, match="ids must be in"):
        tower(too_big_id)
    with pytest.raises(RetrievalError, match="categorical column 1"):
        tower(TowerInput(good.ids, bad_cat, good.dense))


def test_wrong_dtypes_and_empty_batch_are_rejected() -> None:
    tower = Tower(USER_SPEC, CONFIG)
    good = make_batch(USER_SPEC, 2)
    with pytest.raises(RetrievalError, match="ids must be int64"):
        tower(TowerInput(good.ids.int(), good.categorical, good.dense))
    with pytest.raises(RetrievalError, match="dense must be float32"):
        tower(TowerInput(good.ids, good.categorical, good.dense.double()))
    with pytest.raises(RetrievalError, match="empty"):
        tower(make_batch(USER_SPEC, 0))


def test_bad_specs_are_rejected() -> None:
    with pytest.raises(RetrievalError, match="needs ids"):
        TowerSpec(n_ids=0)
    with pytest.raises(RetrievalError, match="categorical size"):
        TowerSpec(n_ids=3, categorical_sizes=(1,))
    with pytest.raises(RetrievalError, match=">= 0"):
        TowerSpec(n_ids=-1, n_dense=2)


def test_loss_needs_a_square_matrix() -> None:
    with pytest.raises(RetrievalError, match="square"):
        in_batch_softmax_loss(torch.zeros((2, 3)))


def test_log_q_correction_lifts_popular_articles() -> None:
    # All raw scores equal. Column 0's article is in 90 % of pairs, column 1's in 10 %.
    # Corrected scores are -log(0.9) and -log(0.1): the rare article gets a boost and the
    # popular one isn't punished for being every other customer's "wrong answer".
    log_q = torch.log(torch.tensor([0.9, 0.1]))
    loss = in_batch_softmax_loss(torch.zeros((2, 2)), log_q=log_q)
    p_row0 = (1 / 0.9) / (1 / 0.9 + 1 / 0.1)
    p_row1 = (1 / 0.1) / (1 / 0.9 + 1 / 0.1)
    expected = -(math.log(p_row0) + math.log(p_row1)) / 2
    assert loss.item() == pytest.approx(expected, rel=1e-5)
    # Equal shares change nothing.
    same = torch.log(torch.tensor([0.5, 0.5]))
    plain = in_batch_softmax_loss(torch.zeros((2, 2)))
    assert in_batch_softmax_loss(torch.zeros((2, 2)), log_q=same).item() == pytest.approx(
        plain.item()
    )


def test_same_article_twice_is_not_a_wrong_answer() -> None:
    # Rows 0 and 1 bought the same article (key 5). For row 0, column 1 is that same
    # article, so it is left out: softmax over 2 columns -> log 2. Row 2: log 3.
    loss = in_batch_softmax_loss(torch.zeros((3, 3)), item_keys=torch.tensor([5, 5, 7]))
    assert loss.item() == pytest.approx((2 * math.log(2) + math.log(3)) / 3, rel=1e-5)


def test_loss_extras_must_match_the_batch() -> None:
    with pytest.raises(RetrievalError, match="log_q"):
        in_batch_softmax_loss(torch.zeros((2, 2)), log_q=torch.zeros(3))
    with pytest.raises(RetrievalError, match="item_keys"):
        in_batch_softmax_loss(torch.zeros((2, 2)), item_keys=torch.zeros(1, dtype=torch.long))


# ------------------------------------------------------------------ learning


def test_loss_of_a_perfect_and_a_clueless_model() -> None:
    perfect = torch.eye(4) * 100.0
    clueless = torch.zeros((4, 4))
    assert in_batch_softmax_loss(perfect).item() < 1e-6
    # All scores equal -> each answer gets probability 1/4 -> loss = log(4).
    assert in_batch_softmax_loss(clueless).item() == pytest.approx(torch.log(torch.tensor(4.0)))


def test_every_part_gets_a_gradient() -> None:
    model = make_model(ModelConfig(output_dim=8, dropout=0.0, id_dropout=0.0))
    loss = in_batch_softmax_loss(model(make_batch(USER_SPEC, 6), make_batch(ITEM_SPEC, 6, 1)))
    loss.backward()  # type: ignore[no-untyped-call]  # torch leaves it unannotated
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert parameter.grad.abs().sum().item() > 0, name


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_overfits_a_tiny_batch(seed: int) -> None:
    """Sanity check: with enough steps the model memorises 16 (customer, article) pairs.

    If this fails, something is wired wrong (for example the loss compares the wrong
    rows), because a model this size can always memorise 16 pairs.
    """
    config = ModelConfig(output_dim=16, hidden_dims=(32,), dropout=0.0, id_dropout=0.0)
    model = make_model(config, seed=seed)
    users, items = make_batch(USER_SPEC, 16, seed), make_batch(ITEM_SPEC, 16, seed + 100)
    # Make the ids unique so every pair can be told apart.
    users = TowerInput(torch.arange(1, 17), users.categorical, users.dense)
    items = TowerInput(torch.arange(1, 17), items.categorical, items.dense)
    optimiser = torch.optim.Adam(model.parameters(), lr=0.01)

    first_loss = in_batch_softmax_loss(model(users, items)).item()
    for _ in range(200):
        optimiser.zero_grad()
        loss = in_batch_softmax_loss(model(users, items))
        loss.backward()  # type: ignore[no-untyped-call]  # torch leaves it unannotated
        optimiser.step()

    model.eval()
    with torch.no_grad():
        scores = model(users, items)
    assert in_batch_softmax_loss(scores).item() < 0.05 < first_loss
    # Every customer now scores their own article highest.
    assert torch.equal(scores.argmax(dim=1), torch.arange(16))


# ------------------------------------------------------------------ config


def test_repo_config_loads() -> None:
    config = load_model_config(REPO_ROOT / "configs" / "retrieval.yaml")
    assert config.output_dim >= 1
    assert config.temperature > 0
    assert isinstance(config.hidden_dims, tuple)


def test_config_from_yaml(tmp_path: Path) -> None:
    path = tmp_path / "retrieval.yaml"
    path.write_text("model:\n  output_dim: 32\n  hidden_dims: [64, 32]\n", encoding="utf-8")
    config = load_model_config(path)
    assert config.output_dim == 32
    assert config.hidden_dims == (64, 32)
    assert config.temperature == ModelConfig().temperature


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ({"output_dim": 0}, "output_dim"),
        ({"output_dim": True}, "output_dim"),
        ({"hidden_dims": 128}, "must be a list"),
        ({"hidden_dims": [0]}, "hidden_dims"),
        ({"dropout": 1.0}, "dropout"),
        ({"id_dropout": "a lot"}, "id_dropout"),
        ({"temperature": 0}, "temperature"),
        ({"temperature": "warm"}, "temperature"),
        ({"layers": 2}, "Unknown key"),
    ],
)
def test_bad_config_values_are_rejected(raw: dict[str, object], message: str) -> None:
    with pytest.raises(RetrievalError, match=message):
        ModelConfig.from_mapping(raw)


def test_missing_config_file_or_section(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_model_config(tmp_path / "nope.yaml")
    empty = tmp_path / "empty.yaml"
    empty.write_text("other: 1\n", encoding="utf-8")
    with pytest.raises(RetrievalError, match="no 'model:' section"):
        load_model_config(empty)


def test_batch_moves_to_a_device() -> None:
    batch = make_batch(USER_SPEC, 2).to("cpu")
    assert batch.ids.device.type == "cpu"
    assert batch.batch_size == 2
