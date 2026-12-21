"""Aggregation of interval readings to ISO weeks (port of v1's labo/scripts/convertir.py).

A week is kept when it is complete in the index. Its energy is the mean reading times the week's length when at
least 90 % of readings are present (missing otherwise); its temperature is the mean; heating degree-days for each
base are sum(max(0, base - T)) per day, scaled to 7 days. Nothing is corrected: outliers stay in.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from edrift.data.site import Site

MIN_SHARE = 0.9
HDD_BASES = tuple(range(10, 23))


def weekly(site: Site, tz: str | None = None) -> pd.DataFrame:
    """One row per ISO week (index: the Monday, a naive date in `tz`, default the site's zone).

    Columns: each energy meter (kWh), `temp_mean` (°C) and `hdd_<base>` (degree-days per week).
    """
    zone = tz or site.meta.local_tz
    index = site.energy.index
    assert isinstance(index, pd.DatetimeIndex)
    local = index.tz_convert(zone).tz_localize(None)
    monday = local.normalize() - pd.to_timedelta(local.day_of_week, unit="D")
    per_week = int(pd.Timedelta(days=7) / site.interval)

    frame = site.energy.copy()
    frame["temp_c"] = site.weather["temp_c"].to_numpy()
    for base in HDD_BASES:
        frame[f"hdd_{base}"] = np.maximum(0.0, base - frame["temp_c"].to_numpy())
    frame.index = monday
    groups = frame.groupby(level=0)
    rows = groups.size()
    present = groups.count()
    means = groups.mean()

    out = pd.DataFrame(index=rows.index[rows >= per_week])
    out.index.name = "week"
    enough = present.loc[out.index] >= MIN_SHARE * per_week
    for meter in site.energy.columns:
        out[meter] = means.loc[out.index, meter].where(enough[meter]) * per_week
    temp_ok = enough["temp_c"]
    out["temp_mean"] = means.loc[out.index, "temp_c"].where(temp_ok)
    for base in HDD_BASES:
        out[f"hdd_{base}"] = means.loc[out.index, f"hdd_{base}"].where(temp_ok) * 7
    return out
