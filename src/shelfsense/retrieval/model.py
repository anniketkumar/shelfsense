"""The two-tower retrieval model: one tower for customers, one for articles.

Each tower turns one customer (or one article) into a vector of ``output_dim`` numbers.
The model is trained so that a customer's vector points in the same direction as the
vectors of articles they buy. Later, FAISS (ADR-002) finds the ~200 article vectors
closest to a customer's vector, and the ranker orders only those (ADR-001).

What goes into a tower (all already turned into numbers by the training code in #21):

- ``ids``: one whole number per row. ``0`` means "unknown" (a new customer or article,
  or an id hidden on purpose by id dropout); real ids are ``1 .. n_ids``.
- ``categorical``: one whole number per category column (age bucket, colour, product
  group ...). ``0`` means "unknown" or missing for each column.
- ``dense``: ordinary numbers (counts, shares, days since ...), already scaled to a small
  range by the training code.

Inside a tower:

1. Each id and each category value looks up its own learned vector (an *embedding*).
2. Those vectors and the dense numbers are joined end to end into one long vector.
3. A small neural network (an *MLP*: Linear -> ReLU -> Dropout, repeated) mixes them.
4. A last Linear layer gives ``output_dim`` numbers, and the vector is divided by its
   length (*L2-normalised*), so every output has length 1.

Because every vector has length 1, the dot product of a customer vector and an article
vector is their cosine similarity: 1 = same direction, 0 = unrelated, -1 = opposite.

Training (#21) shows the model a batch of (customer, article they bought) pairs. For each
customer, the bought article is the right answer and the other articles in the same batch
are wrong answers (*in-batch negatives*). :func:`in_batch_softmax_loss` scores that, with
the optional log-Q popularity correction. The training loop is in
``shelfsense.retrieval.train``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812 (the usual PyTorch spelling)
import yaml
from torch import Tensor, nn

from shelfsense.retrieval import DEFAULT_CONFIG, RetrievalError

# The id / category value that means "unknown". Every vocabulary starts with it.
UNKNOWN: int = 0

# ------------------------------------------------------------------ config


@dataclass(frozen=True)
class ModelConfig:
    """The ``model:`` section of ``configs/retrieval.yaml`` (sizes shared by both towers)."""

    output_dim: int = 64
    id_embedding_dim: int = 32
    categorical_embedding_dim: int = 16
    hidden_dims: tuple[int, ...] = (128,)
    dropout: float = 0.1
    id_dropout: float = 0.1
    temperature: float = 0.05

    def __post_init__(self) -> None:
        def whole(name: str, value: object) -> None:
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise RetrievalError(f"model.{name} must be a whole number >= 1, got {value!r}")

        def share(name: str, value: object) -> None:
            if not isinstance(value, int | float) or isinstance(value, bool):
                raise RetrievalError(f"model.{name} must be a number in [0, 1), got {value!r}")
            if not 0.0 <= value < 1.0:
                raise RetrievalError(f"model.{name} must be a number in [0, 1), got {value!r}")

        whole("output_dim", self.output_dim)
        whole("id_embedding_dim", self.id_embedding_dim)
        whole("categorical_embedding_dim", self.categorical_embedding_dim)
        for size in self.hidden_dims:
            whole("hidden_dims", size)
        share("dropout", self.dropout)
        share("id_dropout", self.id_dropout)
        temperature: object = self.temperature
        if not isinstance(temperature, int | float) or isinstance(temperature, bool):
            raise RetrievalError(f"model.temperature must be > 0, got {temperature!r}")
        if not temperature > 0.0:
            raise RetrievalError(f"model.temperature must be > 0, got {self.temperature!r}")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> ModelConfig:
        known = {f.name for f in fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise RetrievalError(f"Unknown key(s) in model config: {sorted(unknown)}")
        values = dict(raw)
        if "hidden_dims" in values:
            if not isinstance(values["hidden_dims"], list):
                raise RetrievalError(
                    f"model.hidden_dims must be a list, got {values['hidden_dims']!r}"
                )
            values["hidden_dims"] = tuple(values["hidden_dims"])
        return cls(**values)


def load_model_config(path: Path = DEFAULT_CONFIG) -> ModelConfig:
    """Read the ``model:`` section of a YAML config file."""
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run from the repository root.")
    document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    section = document.get("model")
    if not isinstance(section, dict):
        raise RetrievalError(f"{path} has no 'model:' section")
    return ModelConfig.from_mapping(section)


@dataclass(frozen=True)
class TowerSpec:
    """What goes into one tower. The sizes come from the feature tables (#21).

    Attributes:
        n_ids: number of known ids (customers or articles). ``0`` = no id embedding at
            all: the tower then works from features alone.
        categorical_sizes: for each category column, how many values it can take,
            *including* the ``0`` = unknown value. ``(9, 4)`` = two columns, the first
            with values ``0..8``, the second with ``0..3``.
        n_dense: number of ordinary number columns.
    """

    n_ids: int
    categorical_sizes: tuple[int, ...] = ()
    n_dense: int = 0

    def __post_init__(self) -> None:
        if self.n_ids < 0 or self.n_dense < 0:
            raise RetrievalError(f"n_ids and n_dense must be >= 0, got {self}")
        if any(size < 2 for size in self.categorical_sizes):
            raise RetrievalError(
                "every categorical size must be >= 2 (unknown + at least one value), "
                f"got {self.categorical_sizes}"
            )
        if self.n_ids == 0 and not self.categorical_sizes and self.n_dense == 0:
            raise RetrievalError("a tower needs ids, categorical or dense inputs")


@dataclass(frozen=True)
class TowerInput:
    """One batch of rows for one tower (``B`` = number of rows).

    Attributes:
        ids: whole numbers, shape ``[B]``. ``0`` = unknown.
        categorical: whole numbers, shape ``[B, len(categorical_sizes)]``.
        dense: floats, shape ``[B, n_dense]``.
    """

    ids: Tensor
    categorical: Tensor
    dense: Tensor

    @property
    def batch_size(self) -> int:
        return int(self.ids.shape[0])

    def to(self, device: torch.device | str) -> TowerInput:
        """The same batch, moved to ``device`` (for example ``"cuda"`` on Colab)."""
        return TowerInput(self.ids.to(device), self.categorical.to(device), self.dense.to(device))


# ------------------------------------------------------------------ towers


class Tower(nn.Module):
    """Embeddings + MLP that map one batch of rows to unit-length vectors."""

    def __init__(self, spec: TowerSpec, config: ModelConfig) -> None:
        super().__init__()
        self.spec = spec
        self.id_dropout = config.id_dropout
        # +1 because row 0 is the "unknown" id.
        self.id_embedding = (
            nn.Embedding(spec.n_ids + 1, config.id_embedding_dim) if spec.n_ids > 0 else None
        )
        self.categorical_embeddings = nn.ModuleList(
            nn.Embedding(size, config.categorical_embedding_dim) for size in spec.categorical_sizes
        )
        width = (
            (config.id_embedding_dim if spec.n_ids > 0 else 0)
            + config.categorical_embedding_dim * len(spec.categorical_sizes)
            + spec.n_dense
        )
        layers: list[nn.Module] = []
        for hidden in config.hidden_dims:
            layers += [nn.Linear(width, hidden), nn.ReLU(), nn.Dropout(config.dropout)]
            width = hidden
        layers.append(nn.Linear(width, config.output_dim))
        self.mlp = nn.Sequential(*layers)

    def forward(self, batch: TowerInput) -> Tensor:
        """Vectors of shape ``[B, output_dim]``, each with length 1."""
        self._check(batch)
        parts: list[Tensor] = []
        if self.id_embedding is not None:
            ids = batch.ids
            if self.training and self.id_dropout > 0.0:
                hide = torch.rand(ids.shape, device=ids.device) < self.id_dropout
                ids = ids.masked_fill(hide, UNKNOWN)
            parts.append(self.id_embedding(ids))
        for column, embedding in enumerate(self.categorical_embeddings):
            parts.append(embedding(batch.categorical[:, column]))
        if self.spec.n_dense > 0:
            parts.append(batch.dense)
        hidden: Tensor = self.mlp(torch.cat(parts, dim=1))
        return F.normalize(hidden, p=2.0, dim=1)

    def _check(self, batch: TowerInput) -> None:
        """Clear errors for wrong shapes or ids, instead of PyTorch's cryptic ones."""
        spec = self.spec
        size = batch.batch_size
        expect = {
            "ids": (batch.ids, (size,)),
            "categorical": (batch.categorical, (size, len(spec.categorical_sizes))),
            "dense": (batch.dense, (size, spec.n_dense)),
        }
        for name, (tensor, shape) in expect.items():
            if tuple(tensor.shape) != shape:
                raise RetrievalError(
                    f"{name} must have shape {list(shape)}, got {list(tensor.shape)}"
                )
        if size == 0:
            raise RetrievalError("the batch is empty")
        for name, tensor in (("ids", batch.ids), ("categorical", batch.categorical)):
            if tensor.dtype != torch.long:
                raise RetrievalError(f"{name} must be int64 (torch.long), got {tensor.dtype}")
        if batch.dense.dtype != torch.float32:
            raise RetrievalError(f"dense must be float32, got {batch.dense.dtype}")
        if spec.n_ids > 0 and (batch.ids.min() < 0 or batch.ids.max() > spec.n_ids):
            raise RetrievalError(f"ids must be in 0..{spec.n_ids}")
        for column, vocab in enumerate(spec.categorical_sizes):
            values = batch.categorical[:, column]
            if values.min() < 0 or values.max() >= vocab:
                raise RetrievalError(f"categorical column {column} must be in 0..{vocab - 1}")


class TwoTowerModel(nn.Module):
    """A customer tower and an article tower that map into the same vector space."""

    def __init__(self, user_spec: TowerSpec, item_spec: TowerSpec, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.user_tower = Tower(user_spec, config)
        self.item_tower = Tower(item_spec, config)

    def user_vectors(self, users: TowerInput) -> Tensor:
        """Customer vectors, shape ``[B_users, output_dim]``, length 1 each."""
        vectors: Tensor = self.user_tower(users)
        return vectors

    def item_vectors(self, items: TowerInput) -> Tensor:
        """Article vectors, shape ``[B_items, output_dim]``, length 1 each."""
        vectors: Tensor = self.item_tower(items)
        return vectors

    def forward(self, users: TowerInput, items: TowerInput) -> Tensor:
        """Scores of every customer against every article, shape ``[B_users, B_items]``.

        Score = cosine similarity / temperature. With pairs (row ``i`` of ``users`` bought
        row ``i`` of ``items``), the right answers sit on the diagonal.
        """
        scores = self.user_vectors(users) @ self.item_vectors(items).T
        return scores / self.config.temperature


def in_batch_softmax_loss(
    scores: Tensor, log_q: Tensor | None = None, item_keys: Tensor | None = None
) -> Tensor:
    """Cross-entropy where row ``i``'s right answer is column ``i`` (in-batch negatives).

    For each customer, softmax turns their row of scores into probabilities over the
    articles in the batch; the loss is ``-log(probability of the bought article)``,
    averaged over the batch. Lower is better; 0 = always certain and right.

    Args:
        scores: ``[B, B]`` scores from :class:`TwoTowerModel` (pairs on the diagonal).
        log_q: optional ``[B]``, the log of how likely each column's article is to be
            in a batch at all (its share of the training pairs). **Log-Q correction**:
            a best seller shows up as a "wrong answer" in many batches, so without help
            the model learns to push best sellers down. Subtracting ``log_q`` from each
            column's score removes that unfair penalty (Yi et al., 2019, "Sampling-bias-
            corrected neural modeling"). ``None`` = no correction.
        item_keys: optional ``[B]`` whole numbers, one per column, that identify the
            article. When the same article appears twice in a batch, the second copy is
            not really a wrong answer for the first customer, so it is left out of that
            customer's softmax. ``None`` = every other column counts as wrong.
    """
    if scores.ndim != 2 or scores.shape[0] != scores.shape[1] or scores.shape[0] == 0:
        raise RetrievalError(f"scores must be a non-empty square matrix, got {list(scores.shape)}")
    size = scores.shape[0]
    for name, extra in (("log_q", log_q), ("item_keys", item_keys)):
        if extra is not None and tuple(extra.shape) != (size,):
            raise RetrievalError(f"{name} must have shape [{size}], got {list(extra.shape)}")
    if log_q is not None:
        scores = scores - log_q.to(scores.dtype).unsqueeze(0)
    if item_keys is not None:
        same_article = item_keys.unsqueeze(0) == item_keys.unsqueeze(1)
        not_diagonal = ~torch.eye(size, dtype=torch.bool, device=scores.device)
        scores = scores.masked_fill(same_article & not_diagonal, float("-inf"))
    targets = torch.arange(size, device=scores.device)
    return F.cross_entropy(scores, targets)


def count_parameters(module: nn.Module) -> int:
    """How many numbers the model learns (handy for logging the model size)."""
    return sum(p.numel() for p in module.parameters() if p.requires_grad)
