"""Reference numbers from the ``obp`` library on the Open Bandit Dataset (OBD).

This is the *other side* of the comparison in ``src/shelfsense/ope/obd.py``. It does the
same evaluation with obp's own code (its OBD loader, its Bernoulli Thompson Sampling policy
and its IPS / SNIPS / DM / DR classes) and saves every number to a JSON file. Then
``make ope-obd`` runs our estimators on the same data and checks that they agree.

obp 0.5.7 installs only on Python 3.8-3.10, and this project uses 3.11, so this script runs
in its own throwaway environment (see ``requirements.txt`` next to it)::

    uv run --no-project --python 3.10 \\
        --with-requirements scripts/obp_reference/requirements.txt \\
        python scripts/obp_reference/run_obp.py --obd-dir data/raw/open_bandit_dataset

Without ``--obd-dir`` it uses the 10,000-row sample that ships inside obp (good for a quick
check; the full dataset is a separate download). It reads its settings from the ``obd:``
section of ``configs/ope.yaml``, the same section our side reads, so both always do the same
evaluation. This script only imports obp, numpy, pandas and pyyaml; nothing from ``shelfsense``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from obp import __version__ as obp_version
from obp.dataset import OpenBanditDataset
from obp.ope import (
    DirectMethod,
    DoublyRobust,
    InverseProbabilityWeighting,
    SelfNormalizedInverseProbabilityWeighting,
)
from obp.policy import BernoulliTS


def ctr_table(
    action: np.ndarray, position: np.ndarray, reward: np.ndarray, n_actions: int, len_list: int
) -> np.ndarray:
    """Click rate of every (item, position) pair in the log; unseen pairs get the overall rate."""
    clicks = np.zeros((n_actions, len_list))
    shows = np.zeros((n_actions, len_list))
    np.add.at(clicks, (action, position), reward)
    np.add.at(shows, (action, position), 1.0)
    table = np.full((n_actions, len_list), float(reward.mean()))
    seen = shows > 0
    table[seen] = clicks[seen] / shows[seen]
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/ope.yaml"))
    parser.add_argument(
        "--obd-dir", type=Path, default=None, help="OBD folder (default: obp's sample)"
    )
    parser.add_argument("--out", type=Path, default=Path("data/reports/obp_reference.json"))
    args = parser.parse_args()

    settings: dict[str, Any] = yaml.safe_load(args.config.read_text(encoding="utf-8"))["obd"]
    campaign = settings["campaign"]
    start = time.perf_counter()

    dataset = OpenBanditDataset(
        behavior_policy=settings["behavior_policy"], campaign=campaign, data_path=args.obd_dir
    )
    feedback = dataset.obtain_batch_bandit_feedback()
    n = int(feedback["n_rounds"])
    n_actions = int(feedback["n_actions"])
    len_list = int(dataset.len_list)
    action, position = feedback["action"], feedback["position"]
    reward, pscore = feedback["reward"].astype(float), feedback["pscore"]
    table = ctr_table(action, position, reward, n_actions, len_list)
    # A view that repeats the same table for every round, without copying it n times.
    estimated = np.broadcast_to(table, (n, n_actions, len_list))

    # What the target policy really earned: the click rate of its own log. Same number as
    # obp's OpenBanditDataset.calc_on_policy_policy_value_estimate, but that loads every
    # column of the file (about 12 million rows for the full "bts" log), so read only "click".
    target_csv = Path(dataset.data_path).parent.parent / settings["target_policy"] / campaign
    target_csv = target_csv / f"{campaign}.csv"
    on_policy = (
        float(pd.read_csv(target_csv, usecols=["click"])["click"].mean())
        if target_csv.is_file()
        else None
    )

    clip = float(settings["clip"])
    estimators = {
        "ips": (InverseProbabilityWeighting(), False),
        "snips": (SelfNormalizedInverseProbabilityWeighting(), False),
        "dm": (DirectMethod(), True),
        "dr": (DoublyRobust(), True),
        "ips_clip": (InverseProbabilityWeighting(lambda_=clip), False),
        "dr_clip": (DoublyRobust(lambda_=clip), True),
    }
    with_ci = n <= int(settings["ci_max_rounds"])

    seeds = []
    for seed in settings["seeds"]:
        # The policy ZOZOTOWN really ran in the "bts" log, with its published prior.
        policy = BernoulliTS(
            n_actions=n_actions,
            len_list=len_list,
            is_zozotown_prior=True,
            campaign=campaign,
            random_state=seed,
        )
        dist_kl = policy.compute_batch_action_dist(n_rounds=1, n_sim=settings["n_sim"])[0]
        action_dist = np.broadcast_to(dist_kl, (n, n_actions, len_list))
        values: dict[str, float] = {}
        intervals: dict[str, dict[str, float]] = {}
        for name, (estimator, needs_model) in estimators.items():
            inputs: dict[str, Any] = {
                "reward": reward,
                "action": action,
                "position": position,
                "pscore": pscore,
                "action_dist": action_dist,
            }
            if needs_model:
                inputs["estimated_rewards_by_reg_model"] = estimated
            values[name] = float(estimator.estimate_policy_value(**inputs))
            if with_ci:
                raw = estimator.estimate_interval(
                    **inputs,
                    alpha=1 - settings["ci_level"],
                    n_bootstrap_samples=settings["n_boot"],
                    random_state=seed,
                )
                lower, upper = (v for k, v in raw.items() if "CI" in k)
                intervals[name] = {"lower": float(lower), "upper": float(upper)}
        seeds.append(
            {
                "seed": seed,
                "action_dist": dist_kl.tolist(),
                "estimates": values,
                "intervals": intervals or None,
            }
        )
        print(f"seed {seed}: " + ", ".join(f"{k} {v:.6f}" for k, v in values.items()))

    report = {
        "obp_version": obp_version,
        "obd_dir": str(args.obd_dir if args.obd_dir else dataset.data_path.parent.parent),
        "sample": args.obd_dir is None,
        "settings": settings,
        "n_rounds": n,
        "n_actions": n_actions,
        "len_list": len_list,
        "logged_click_rate": float(reward.mean()),
        "on_policy_value": on_policy,
        "ctr_table": table.tolist(),
        "seeds": seeds,
        "seconds": round(time.perf_counter() - start, 1),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.out} ({report['seconds']} s)")


if __name__ == "__main__":
    main()
