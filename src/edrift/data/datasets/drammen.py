"""COFACTOR Drammen: 45 public buildings in Drammen, Norway, hourly, 2018-2022.

Source: Zenodo, doi:10.5281/zenodo.14752397, licence CC BY 4.0. Raw files are never copied into this repository;
`EDRIFT_DATA_DIR` points to the folder that holds `drammen/building_<id>.txt`.

File layout: `key;value` metadata lines, three column-description lines (category, unit, label), then a
`TimeStamp;...` header and hourly rows. Energies are in Wh, temperature in °C. Timestamps carry a fixed +01:00
offset (`Etc/GMT-1`, no daylight saving); they are converted to UTC here and treated as interval starts.
"""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd

from edrift.data.paths import data_dir
from edrift.data.site import Site, SiteMeta

CATEGORIES = {"Kdg": "kindergarten", "Sch": "school", "Nsh": "nursing home", "Off": "office"}
WEATHER = {"Tout": "temp_c", "SolGlob": "solar_wm2", "WindSpd": "wind_ms"}
HEAT_PRIORITY = ("HtTot", "HtDH")
_NOT_ENERGY = {"Tout", "SolGlob", "WindSpd", "WindDir"}


def building_ids(root: Path | None = None) -> list[str]:
    folder = (root or data_dir()) / "drammen"
    return sorted(p.stem.removeprefix("building_") for p in folder.glob("building_*.txt"))


def load(building_id: str, root: Path | None = None) -> Site:
    path = (root or data_dir()) / "drammen" / f"building_{building_id}.txt"
    lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    header = next((i for i, line in enumerate(lines) if line.startswith("TimeStamp")), None)
    if header is None:
        raise ValueError(f"no TimeStamp header in {path}")

    raw_meta: dict[str, str] = {}
    for line in lines[:header]:
        if ";" in line and not line.startswith(";"):
            key, value = line.split(";", 1)
            raw_meta[key.strip()] = value.strip().strip(";").strip()

    table = pd.read_csv(io.StringIO("\n".join(lines[header:])), sep=";", na_values=["", "NaN", "nan"])
    table.columns = [c.strip() for c in table.columns]
    index = pd.DatetimeIndex(pd.to_datetime(table.pop("TimeStamp"), format="%Y-%m-%dT%H:%M:%S%z", utc=True))
    table.index = index
    table = table.apply(pd.to_numeric, errors="coerce").astype(float)
    table = table[~table.index.duplicated(keep="first")].sort_index()
    full = pd.date_range(table.index[0], table.index[-1], freq="h", tz="UTC")
    table = table.reindex(full)

    energy = table[[c for c in table.columns if c not in _NOT_ENERGY]] / 1000.0  # Wh -> kWh
    weather = pd.DataFrame(
        {name: table[col] if col in table.columns else float("nan") for col, name in WEATHER.items()},
        index=full,
    ).astype(float)

    primary = {"electricity": "ElImp"} if "ElImp" in energy.columns else {}
    heat = next((c for c in HEAT_PRIORITY if c in energy.columns), None)
    if heat:
        primary["heat"] = heat

    def number(key: str) -> float | None:
        try:
            return float(raw_meta[key])
        except (KeyError, ValueError):
            return None

    year = number("year_of_construction")
    meta = SiteMeta(
        site_id=f"drammen-{building_id}",
        source="COFACTOR Drammen (CC BY 4.0)",
        category=CATEGORIES.get(raw_meta.get("building_category", ""), raw_meta.get("building_category")),
        floor_area_m2=number("floor_area"),
        year_built=int(year) if year else None,
        country="NO",
        local_tz="Europe/Oslo",
        notes=raw_meta.get("notes") or None,
        primary_meters=primary,
        attributes={k: v for k, v in raw_meta.items() if k not in {"Header_line", "notes"}},
    )
    return Site(meta=meta, energy=energy, weather=weather, interval=pd.Timedelta(hours=1))
