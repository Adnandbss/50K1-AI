"""UCI "Steel Industry Energy Consumption": one steel plant in South Korea, 15-minute readings, 2018.

Source: UCI Machine Learning Repository (dataset 851), licence CC BY 4.0. Expected at
`EDRIFT_DATA_DIR/acier/Steel_industry_data.csv`. Timestamps are local (Asia/Seoul, no daylight saving) and mark
the end of each 15-minute interval; they are shifted to interval starts and converted to UTC. The dataset has no
weather columns, so the weather frame is all NaN.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from edrift.data.paths import data_dir
from edrift.data.site import Site, SiteMeta

INTERVAL = pd.Timedelta(minutes=15)


def load(root: Path | None = None) -> Site:
    path = (root or data_dir()) / "acier" / "Steel_industry_data.csv"
    table = pd.read_csv(path, encoding="utf-8-sig")
    ends = pd.to_datetime(table.pop("date"), format="%d/%m/%Y %H:%M")
    # Source quirk: the reading that ends at midnight is stamped with the day it closes, not the next day
    # ("01/01/2018 00:00" follows "01/01/2018 23:45"). Without this shift every midnight row lands 24 h early.
    midnight = (ends.dt.hour == 0) & (ends.dt.minute == 0)
    ends = ends + pd.to_timedelta(midnight.astype(int), unit="D")
    index = pd.DatetimeIndex((ends - INTERVAL).dt.tz_localize("Asia/Seoul").dt.tz_convert("UTC"))
    energy = pd.DataFrame({"Usage_kWh": table["Usage_kWh"].astype(float).to_numpy()}, index=index)
    if energy.index.has_duplicates:
        raise ValueError(f"duplicate timestamps in {path} after the midnight fix")
    energy = energy.sort_index()
    full = pd.date_range(energy.index[0], energy.index[-1], freq=INTERVAL, tz="UTC")
    energy = energy.reindex(full)
    weather = pd.DataFrame(float("nan"), index=full, columns=["temp_c", "solar_wm2", "wind_ms"])
    meta = SiteMeta(
        site_id="uci-steel",
        source="UCI Steel Industry Energy Consumption (CC BY 4.0)",
        category="steel plant",
        country="KR",
        local_tz="Asia/Seoul",
        primary_meters={"electricity": "Usage_kWh"},
    )
    return Site(meta=meta, energy=energy, weather=weather, interval=INTERVAL)
