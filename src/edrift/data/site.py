"""Canonical in-memory representation of a metered site.

Every loader returns a `Site`: energy readings per meter in kWh per interval, weather on the same index,
and metadata. Timestamps are timezone-aware, in UTC, and mark the start of each interval.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import pandera.pandas as pa
from pydantic import BaseModel, Field

WEATHER_COLUMNS = ("temp_c", "solar_wm2", "wind_ms")


class SiteMeta(BaseModel):
    site_id: str
    source: str
    category: str | None = None
    floor_area_m2: float | None = None
    year_built: int | None = None
    local_tz: str = Field(description="IANA zone used for hour-of-day and day-of-week features")
    country: str | None = Field(default=None, description="ISO 3166 code; sets the public-holiday calendar")
    notes: str | None = None
    primary_meters: dict[str, str] = Field(default_factory=dict, description="energy type -> meter column")
    attributes: dict[str, str] = Field(default_factory=dict, description="other raw metadata, as provided")


@dataclass(frozen=True)
class Site:
    meta: SiteMeta
    energy: pd.DataFrame
    weather: pd.DataFrame
    interval: pd.Timedelta

    def __post_init__(self) -> None:
        check_index(self.energy.index, self.interval)
        energy_schema().validate(self.energy)
        weather_schema().validate(self.weather)
        if not self.energy.index.equals(self.weather.index):
            raise ValueError("energy and weather must share the same index")

    def meter(self, name: str) -> pd.Series:
        """One meter's readings, by column name or by energy type (`electricity`, `heat`)."""
        column = self.meta.primary_meters.get(name, name)
        if column not in self.energy.columns:
            raise KeyError(f"unknown meter {name!r} for site {self.meta.site_id}")
        return self.energy[column]

    def local_index(self) -> pd.DatetimeIndex:
        """The index in the site's local time, for schedule and occupancy features."""
        index = self.energy.index
        assert isinstance(index, pd.DatetimeIndex)
        return index.tz_convert(self.meta.local_tz)


def check_index(index: pd.Index, interval: pd.Timedelta) -> None:
    """Every frame of a `Site` is indexed by unique, sorted, regular UTC interval starts."""
    if not isinstance(index, pd.DatetimeIndex):
        raise ValueError("index must be a DatetimeIndex")
    if index.tz is None or str(index.tz) != "UTC":
        raise ValueError(f"index must be UTC, got {index.tz}")
    if not index.is_unique:
        raise ValueError("duplicate timestamps")
    if not index.is_monotonic_increasing:
        raise ValueError("timestamps not sorted")
    steps = index[1:] - index[:-1]
    if len(steps) and not (steps == interval).all():
        raise ValueError(f"index must be regular at {interval}")


def energy_schema() -> pa.DataFrameSchema:
    """Energy frame: one float column per meter, kWh per interval, NaN when missing.

    Negative or implausible values are allowed here on purpose: they are reported by `quality`, not rejected,
    because the point of the product is to see what real meter data looks like.
    """
    return pa.DataFrameSchema(
        columns={r".+": pa.Column(float, nullable=True, regex=True)},
        strict=False,
    )


def weather_schema() -> pa.DataFrameSchema:
    return pa.DataFrameSchema(
        columns={
            "temp_c": pa.Column(float, nullable=True, checks=pa.Check.in_range(-60, 60, ignore_na=True)),
            "solar_wm2": pa.Column(float, nullable=True, required=False),
            "wind_ms": pa.Column(float, nullable=True, required=False),
        },
        strict=True,
    )
