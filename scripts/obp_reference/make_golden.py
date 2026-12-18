"""Write ``tests/ope/fixtures/obp_golden.json``: a small made-up log plus obp's answers on it.

CI cannot install obp (it needs Python 3.10 and PyTorch), so obp's answers are computed
once, here, and saved next to the inputs. ``tests/ope/test_obd.py`` then checks that our
estimators give the same numbers. Unlike the OBD check (where the target policy is the same
in every round), every round here has its own target probabilities, propensities and reward
model, so the per-round paths of the formulas are tested too. No real data is involved.

Run it from the repository root, in the obp environment (see requirements.txt)::

    uv run --no-project --python 3.10 \\
        --with-requirements scripts/obp_reference/requirements.txt \\
        python scripts/obp_reference/make_golden.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from obp import __version__ as obp_version
from obp.ope import (
    DirectMethod,
    DoublyRobust,
    InverseProbabilityWeighting,
    SelfNormalizedInverseProbabilityWeighting,
)

OUT = Path("tests/ope/fixtures/obp_golden.json")
N_ROUNDS, N_ACTIONS, LEN_LIST, CLIP = 200, 6, 3, 4.0


def main() -> None:
    rng = np.random.default_rng(31)
    action = rng.integers(0, N_ACTIONS, N_ROUNDS)
    position = rng.integers(0, LEN_LIST, N_ROUNDS)
    pscore = rng.uniform(0.05, 0.6, N_ROUNDS).round(6)
    reward = (rng.random(N_ROUNDS) < 0.3).astype(float)
    logits = rng.normal(size=(N_ROUNDS, N_ACTIONS, LEN_LIST))
    # Rounded to 8 decimals to keep the file small; obp's answers are computed on the
    # rounded numbers, so nothing is lost.
    action_dist = (np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)).round(8)
    # obp's DM divides by each row's total, ours assumes it is 1: make the last item take up
    # the rounding so every row adds up to 1 (to the last bit), as a real policy's would.
    action_dist[:, -1, :] = 1 - action_dist[:, :-1, :].sum(axis=1)
    estimated = rng.uniform(0.05, 0.6, (N_ROUNDS, N_ACTIONS, LEN_LIST)).round(8)
    inputs = {
        "reward": reward,
        "action": action,
        "position": position,
        "pscore": pscore,
        "action_dist": action_dist,
    }
    model = {**inputs, "estimated_rewards_by_reg_model": estimated}
    values = {
        "ips": InverseProbabilityWeighting().estimate_policy_value(**inputs),
        "snips": SelfNormalizedInverseProbabilityWeighting().estimate_policy_value(**inputs),
        "dm": DirectMethod().estimate_policy_value(**model),
        "dr": DoublyRobust().estimate_policy_value(**model),
        "ips_clip": InverseProbabilityWeighting(lambda_=CLIP).estimate_policy_value(**inputs),
        "dr_clip": DoublyRobust(lambda_=CLIP).estimate_policy_value(**model),
    }
    golden = {
        "obp_version": obp_version,
        "clip": CLIP,
        "inputs": {k: v.tolist() for k, v in model.items()},
        "obp": {k: float(v) for k, v in values.items()},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(golden) + "\n", encoding="utf-8")
    print(f"Saved {OUT}: " + ", ".join(f"{k} {v:.6f}" for k, v in golden["obp"].items()))


if __name__ == "__main__":
    main()
