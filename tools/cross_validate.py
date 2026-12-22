"""C2 on the train cases, each building scored by a model that never saw it: what to expect of C2 on new buildings.

The dev split has too few buildings to say it. Prints top-1 with a building-cluster interval, and C1's for comparison
(its rules are fixed, so they need no folds).
Usage: uv run python tools/cross_validate.py   (needs runs/features.csv, from tools/make_features.py)
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from edrift.bench.candidates import ml, rules
from edrift.bench.faults import FAULTS
from edrift.bench.features import NAMES

ROOT = Path(__file__).resolve().parents[1]
BOOTSTRAP = 2000


def answers_for(job: tuple[pd.DataFrame, pd.Series, str]) -> dict[str, str]:
    """The answers for one building's cases, from a model trained on the others."""
    features, labels, building = job
    held_out = features["building"] == building
    model = ml.train(features[~held_out], labels[~held_out])
    return {a.case_id: a.top or a.status for a in ml.answers(model, features[held_out].reset_index(drop=True))}


def main() -> None:
    lines = (ROOT / "benchmark" / "cases" / "train.jsonl").read_text().splitlines()
    expected = {c["case_id"]: c["expected"] for c in map(json.loads, lines)}
    features = pd.read_csv(ROOT / "runs" / "features.csv")
    features = features[features["split"] == "train"].reset_index(drop=True)
    labels = features["case_id"].map(expected)
    buildings = list(features["building"].unique())
    found: dict[str, str] = {}
    with ProcessPoolExecutor(6) as pool:
        for part in pool.map(answers_for, [(features, labels, b) for b in buildings]):
            found.update(part)
    right = np.array([found[i] == expected[i] for i in features["case_id"]])
    groups = [right[(features["building"] == b).to_numpy()] for b in buildings]
    rng = np.random.default_rng(1)
    draws = []
    for _ in range(BOOTSTRAP):  # resample buildings, not cases
        picked = rng.integers(len(groups), size=len(groups))
        draws.append(np.concatenate([groups[k] for k in picked]).mean())
    low, high = np.quantile(draws, [0.025, 0.975])
    each = [g.mean() for g in groups]
    print(f"C2 on {len(right)} train cases, by building left out: top-1 {right.mean():.0%} [{low:.0%}, {high:.0%}]; "
          f"from {min(each):.0%} to {max(each):.0%} by building")  # fmt: skip
    c1 = {r["case_id"]: rules.answer(r["case_id"], {k: r[k] for k in NAMES}) for _, r in features.iterrows()}
    print(f"C1 on the same cases: {np.mean([(a.top or a.status) == expected[i] for i, a in c1.items()]):.0%}")
    quiet = [i for i in features["case_id"] if expected[i] in ("weather", "no_fault")]
    blamed = [
        np.mean([top in FAULTS for top in tops]) for tops in ([found[i] for i in quiet], [c1[i].top for i in quiet])
    ]
    print(
        f"A fault ranked first on the {len(quiet)} weather and no-fault cases: C2 {blamed[0]:.0%}, C1 {blamed[1]:.0%}"
    )


if __name__ == "__main__":
    main()
