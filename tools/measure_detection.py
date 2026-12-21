"""How the daily drift detector behaves on real Drammen electricity data, with and without injected faults.

Prints the numbers quoted in docs/decisions.md (phase 1):
1. share of 2019 days inside an episode, TOWT fitted on 2018, nothing injected;
2. share of six-week windows (starting 4 February and 7 October 2019) with a rise flagged after the start, nothing
   injected: the false alarm rate;
3. the same rate with each fault injected at a low and a high size.
Usage: uv run python tools/measure_detection.py   (needs the raw data, see EDRIFT_DATA_DIR)
"""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

from edrift.bench.faults import FaultSpec, inject, site_profile
from edrift.data.datasets import drammen
from edrift.drift.hourly import hourly_drift

BASELINE = (pd.Timestamp("2018-01-01", tz="UTC"), pd.Timestamp("2019-01-01", tz="UTC"))
STARTS = ("2019-02-04", "2019-10-07")
WINDOW = timedelta(days=42)
GRID: dict[str, list[tuple[str, str | None, dict[str, float]]]] = {
    "night_baseload": [("low", None, {"share": 0.2}), ("high", None, {"share": 0.6})],
    "schedule_shift": [("low", "later_end", {"hours": 1}), ("high", "earlier_start", {"hours": 3})],
    "weekend_operation": [("low", None, {"share": 0.3}), ("high", None, {"share": 1.0})],
    "heating_sensitivity": [("low", None, {"share": 0.2}), ("high", None, {"share": 0.6})],
    "step_change": [("low", None, {"share": 0.06}), ("high", None, {"share": 0.2})],
}


def flags_rise(load: pd.Series, temp: pd.Series, tz: str, start: str) -> bool:
    begin = pd.Timestamp(start, tz="UTC")
    drift = hourly_drift("m", load, temp, tz, BASELINE, begin + WINDOW).drift
    return any(e.direction == "over" and e.end >= pd.Timestamp(start) for e in drift.episodes)


def main() -> None:
    in_episode, days = 0, 0
    clean: list[bool] = []
    injected: dict[tuple[str, str], list[bool]] = {}
    for building in drammen.building_ids():
        site = drammen.load(building)
        load, temp, tz = site.meter("electricity"), site.weather["temp_c"], site.meta.local_tz
        year = hourly_drift(building, load, temp, tz, BASELINE, pd.Timestamp("2020-01-01", tz="UTC"))
        compared = ~np.isnan(year.drift.z) | year.drift.low_reference
        covered = np.zeros(len(compared), dtype=bool)
        for e in year.drift.episodes:
            covered[e.first : e.last + 1] = True
        in_episode += int((covered & compared).sum())
        days += int(compared.sum())
        rows = (load.index >= BASELINE[0]) & (load.index < BASELINE[1])
        profile = site_profile(load[rows], temp[rows], year.model.occupied, tz)
        for start in STARTS:
            clean.append(flags_rise(load, temp, tz, start))
            begin = pd.Timestamp(start, tz="UTC").to_pydatetime()
            for cause, levels in GRID.items():
                for level, subtype, params in levels:
                    spec = FaultSpec(cause=cause, subtype=subtype, start=begin, params=params)  # type: ignore[arg-type]
                    hit = flags_rise(inject(load, temp, spec, profile), temp, tz, start)
                    injected.setdefault((cause, level), []).append(hit)
    print(f"2019 days inside an episode, nothing injected: {in_episode / days:.1%} ({in_episode}/{days} days)")
    print(f"six-week windows flagged with nothing injected: {np.mean(clean):.0%} of {len(clean)}")
    for (cause, level), hits in injected.items():
        print(f"  {cause:20s} {level:4s} flagged {np.mean(hits):.0%} of {len(hits)}")


if __name__ == "__main__":
    main()
