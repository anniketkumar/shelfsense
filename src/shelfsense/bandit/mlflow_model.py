"""The registered ``bandit-policy`` model: a thin MLflow wrapper around the saved state.

What matters is the artifact ``bandit_policy.json`` (settings, ``A``, ``b`` and the
feature scaling), which :func:`shelfsense.bandit.replay.load_policy` turns back into a
frozen policy. The wrapper only makes the folder a valid MLflow model, so it can be
registered and loaded by alias like the retriever and the ranker.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from mlflow.pyfunc.model import PythonModel


class BanditPolicyModel(PythonModel):
    """``predict`` gives the policy's reward guess for (context, item, prior) rows.

    Input columns: ``context`` and ``item`` (lists of numbers, as in
    :class:`~shelfsense.bandit.policies.Candidates`) and ``prior`` (the calibrated
    ranker probability). Output: ``prior + θ · x`` per row.
    """

    def load_context(self, context: Any) -> None:
        from shelfsense.bandit.replay import policy_from_state

        with open(context.artifacts["policy"], encoding="utf-8") as handle:
            self.state = json.load(handle)
        self.policy = policy_from_state(self.state)

    def predict(self, context: Any, model_input: pd.DataFrame, params: Any = None) -> np.ndarray:
        out = []
        for _, row in model_input.iterrows():
            x = self.policy.features(
                np.asarray(row["context"], dtype=np.float64),
                np.asarray(row["item"], dtype=np.float64).reshape(1, -1),
            )
            out.append(float(row["prior"]) + float(self.policy.model.mean(x)[0]))
        return np.asarray(out)
