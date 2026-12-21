"""Median of each tool measure by expected cause, on the train and dev splits only (never test).

Used to design and check the tools and the rules; the figures quoted in docs/decisions.md come from here.
Usage: uv run python tools/feature_summary.py   (needs runs/features.csv, from tools/make_features.py)
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from edrift.bench.cases import Case

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = [
    "gap_share", "share_occupied", "share_working", "base_change", "unoccupied_gap_share", "start_shift",
    "weekend_ratio_change", "slope_minus_gap_z", "expected_change", "temp_drop", "readings_far_above",
]  # fmt: skip


def main() -> None:
    truth = {}
    for split in ("train", "dev"):
        for line in (ROOT / "benchmark" / "cases" / f"{split}.jsonl").read_text().splitlines():
            case = Case.model_validate_json(line)
            truth[case.case_id] = case.expected
    features = pd.read_csv(ROOT / "runs" / "features.csv")
    features = features[features["split"].isin(["train", "dev"])].copy()
    features["expected"] = features["case_id"].map(truth)
    pd.set_option("display.width", 250)
    print(f"{len(features)} cases (train and dev), median by expected cause:")
    print(features.groupby("expected")[COLUMNS].median().round(3).to_string())


if __name__ == "__main__":
    main()
