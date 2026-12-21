"""Compute the tool measures of every benchmark case (all splits) into runs/features.csv.

The file is a cache, rebuilt from the raw data and the case files; it is not committed.
Usage: uv run python tools/make_features.py   (needs the raw data, see EDRIFT_DATA_DIR)
"""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from edrift.bench.cases import Case, host, materialize
from edrift.bench.features import features

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "benchmark" / "cases"
OUT = ROOT / "runs" / "features.csv"


WORKERS = 6


def rows_of(batch: list[Case]) -> list[dict[str, object]]:
    """The measures of one building's cases."""
    h = host(batch[0].building)
    return [{"case_id": c.case_id, "split": c.split, "building": c.building, **features(materialize(c, h))}
            for c in batch]  # fmt: skip


def main() -> None:
    started, order = time.time(), []
    batches: dict[str, list[Case]] = {}
    for split in ("train", "dev", "test"):
        for line in (CASES / f"{split}.jsonl").read_text().splitlines():
            case = Case.model_validate_json(line)
            order.append(case.case_id)
            batches.setdefault(case.building, []).append(case)
    with ProcessPoolExecutor(WORKERS) as pool:
        largest_first = sorted(batches.values(), key=len, reverse=True)
        rows = {r["case_id"]: r for part in pool.map(rows_of, largest_first) for r in part}
    OUT.parent.mkdir(exist_ok=True)
    pd.DataFrame([rows[case_id] for case_id in order]).to_csv(OUT, index=False)
    print(f"{len(rows)} cases in {time.time() - started:.0f} s -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
