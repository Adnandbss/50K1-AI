"""Runs of identical non-zero readings on the 51 Drammen series, by duration: the evidence for the 24 h stuck rule.

Usage: uv run python tools/count_flat_runs.py   (needs the raw data, see EDRIFT_DATA_DIR)
"""

from __future__ import annotations

from collections import Counter

import pandas as pd

from edrift.data.datasets import drammen
from edrift.data.quality import QualityRules, assess

BANDS = ((6, 12, "6-11 h"), (12, 24, "12-23 h"), (24, None, "24 h or more"))


def main() -> None:
    rules = QualityRules(min_stuck=pd.Timedelta(hours=6))
    counts: Counter[str] = Counter()
    series_with_short = 0
    for building in drammen.building_ids():
        site = drammen.load(building)
        for column in site.meta.primary_meters.values():
            runs = [i for i in assess(site.energy[column], site.interval, rules).issues if i.kind == "stuck"]
            hours = [round(i.n_points * site.interval / pd.Timedelta(hours=1)) for i in runs]
            for low, high, label in BANDS:
                counts[label] += sum(1 for h in hours if h >= low and (high is None or h < high))
            series_with_short += any(6 <= h < 12 for h in hours)
    for _, _, label in BANDS:
        print(f"{label}: {counts[label]} runs")
    print(f"series with at least one 6-11 h run: {series_with_short}")


if __name__ == "__main__":
    main()
