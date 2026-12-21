"""What every analysis tool works on: one meter of one site, up to the data freeze, with its reference.

The reference period is the 12 months ending one week before the start of the period under investigation (and
never before the first reading). A TOWT model fitted on it gives the expected load at every hour, with the actual
weather: comparing actual and expected separates what the weather explains from what it does not.

Tools raise `ToolError` with a message meant for the caller (a person or an agent) when a request cannot be
answered: a meter the site does not have, a period with no data, too little history.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from functools import cached_property

import numpy as np
import pandas as pd

from edrift.analysis.calendar import day_types, holiday_calendar
from edrift.baseline.towt import Holidays, TowtModel, day_of_week, fit_towt
from edrift.data.site import Site

REFERENCE_DAYS = 365
REFERENCE_GAP = timedelta(days=7)
MIN_REFERENCE_DAYS = 56


def rounded(x: float | None, digits: int = 2) -> float | None:
    """A float fit for a tool result: rounded, and None instead of NaN or infinity."""
    return None if x is None or not np.isfinite(x) else round(float(x), digits)


class ToolError(ValueError):
    """A request the data cannot answer; the message says why and what is available."""


@dataclass(frozen=True)
class Window:
    start: pd.Timestamp
    """UTC, inclusive"""
    end: pd.Timestamp
    """UTC, exclusive"""
    label: str

    def mask(self, index: pd.DatetimeIndex) -> np.ndarray:
        return np.asarray((index >= self.start) & (index < self.end))


class Workspace:
    def __init__(self, site: Site, meter: str, period_start: date, period_end: date) -> None:
        self.site = site
        self.meter_name = meter
        self.tz = site.meta.local_tz
        index = site.energy.index
        assert isinstance(index, pd.DatetimeIndex)
        self.index = index
        self.data_end = index[-1] + site.interval
        self.period = self.window(period_start, period_end, "investigated period")

    # --- data -------------------------------------------------------------------------------------------------
    @cached_property
    def load(self) -> pd.Series:
        available = sorted(self.site.meta.primary_meters)
        if self.meter_name not in self.site.meta.primary_meters:
            raise ToolError(f"this site has no {self.meter_name} meter; available meters: {', '.join(available)}")
        return self.site.meter(self.meter_name)

    @property
    def temp(self) -> pd.Series:
        return self.site.weather["temp_c"]

    @cached_property
    def local(self) -> pd.DatetimeIndex:
        return self.index.tz_convert(self.tz)

    @cached_property
    def day_type(self) -> np.ndarray:
        return day_types(self.local, self.site.meta.country)

    @property
    def holidays(self) -> Holidays | None:
        return holiday_calendar(self.site.meta.country)

    # --- windows ----------------------------------------------------------------------------------------------
    def window(self, start: date, end: date, label: str) -> Window:
        """[start, end] in local calendar days, clipped to the data. Raises if nothing is left."""
        if end < start:
            raise ToolError(f"{label}: end {end} is before start {start}")
        first = pd.Timestamp(start).tz_localize(self.tz, nonexistent="shift_forward", ambiguous=False).tz_convert("UTC")
        last = (pd.Timestamp(end) + timedelta(days=1)).tz_localize(
            self.tz, nonexistent="shift_forward", ambiguous=False
        )
        last = last.tz_convert("UTC")
        if first >= self.data_end:
            freeze = self.data_end.tz_convert(self.tz)
            raise ToolError(f"{label}: no data from {start}; readings stop at {freeze:%Y-%m-%d %H:%M} local time")
        if last <= self.index[0]:
            raise ToolError(f"{label}: no data before {self.index[0].tz_convert(self.tz):%Y-%m-%d}")
        return Window(max(first, self.index[0]), min(last, self.data_end), label)

    def pick(self, start: date | None, end: date | None) -> Window:
        """The investigated period, unless both bounds are given. Raises if the meter has no reading in it."""
        window = self.window(start, end, "period") if start and end else self.period
        if not self.load[window.mask(self.index)].notna().any():
            raise ToolError(f"no reading from this meter from {self.describe(window)}: nothing to analyse")
        return window

    def overlaps_reference(self, window: Window) -> bool:
        """True when the window shares days with the reference period, where the model was fitted: a gap there is
        smaller than it would be on unseen data."""
        return bool(window.start < self.reference.end and window.end > self.reference.start)

    @cached_property
    def reference(self) -> Window:
        # computed on calendar dates, then localized: subtracting days from a local time shifts it by an hour across
        # a clock change
        first_day = self.period.start.tz_convert(self.tz).date()
        end = self._local_midnight(first_day - REFERENCE_GAP)
        start = max(self._local_midnight(first_day - REFERENCE_GAP - timedelta(days=REFERENCE_DAYS)), self.index[0])
        if (end - start).days < MIN_REFERENCE_DAYS:
            raise ToolError(
                f"only {(end - start).days} days of history before the investigated period; at least "
                f"{MIN_REFERENCE_DAYS} are needed for a reference"
            )
        return Window(start, end, "reference period")

    def _local_midnight(self, day: date) -> pd.Timestamp:
        local = pd.Timestamp(day).tz_localize(self.tz, nonexistent="shift_forward", ambiguous=False)
        return local.tz_convert("UTC")

    # --- model ------------------------------------------------------------------------------------------------
    @cached_property
    def model(self) -> TowtModel:
        """TOWT on the reference period; public holidays count as Sundays; no temperature terms without weather."""
        rows = self.reference.mask(self.index)
        temp = self.temp[rows]
        return fit_towt(self.load[rows], self.tz, None if temp.isna().all() else temp, self.holidays)

    @cached_property
    def expected(self) -> pd.Series:
        """Hourly load the reference model expects, with the actual weather (NaN where it cannot say)."""
        temp = self.temp.to_numpy() if self.model.knots is not None else None
        return pd.Series(self.model.predict(self.index, temp), index=self.index)

    @cached_property
    def occupied(self) -> np.ndarray:
        """Per reading: the hour of the week is an occupied one in the reference model."""
        slot = day_of_week(self.local, self.holidays) * 24 + self.local.hour.to_numpy()
        hourly = self.model.occupied if len(self.model.occupied) == 168 else self.model.occupied.reshape(168, -1).any(1)
        return hourly[slot]

    def describe(self, window: Window) -> str:
        first = window.start.tz_convert(self.tz)
        last = (window.end - self.site.interval).tz_convert(self.tz)
        return f"{first:%Y-%m-%d} to {last:%Y-%m-%d}"
