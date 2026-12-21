"""Compute the tool measures of every benchmark case (all splits) into runs/features.csv.

The file is a cache, rebuilt from the raw data and the case files; it is not committed.
Usage: uv run python tools/make_features.py   (needs the raw data, see EDRIFT_DATA_DIR)
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from edrift.bench.cases import Case, host, materialize
from edrift.bench.features import features

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "benchmark" / "cases"
OUT = ROOT / "runs" / "features.csv"


def main() -> None:
    rows, hosts, started = [], {}, time.time()
    for split in ("train", "dev", "test"):
        for line in (CASES / f"{split}.jsonl").read_text().splitlines():
            case = Case.model_validate_json(line)
            h = hosts.setdefault(case.building, host(case.building))
            rows.append({"case_id": case.case_id, "split": split, "building": case.building,
                         **features(materialize(case, h))})  # fmt: skip
    OUT.parent.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"{len(rows)} cases in {time.time() - started:.0f} s -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
