"""Time-of-week and temperature (TOWT) baseline, following LBNL's RMV2.0 implementation.

load = a[interval of week] + piecewise-linear f(temperature), fitted separately for occupied and unoccupied
intervals of the week (RMV2.0 `R/towt_baseline.R`, function `fitLBNLregress`):

- one coefficient per interval of the week, at the data's own step (168 for hourly data, 672 for 15 minutes),
  in the site's local time, so schedules show up as they are run;
- temperature enters through segments split at 40, 55, 65, 80 and 90 °F (4.4, 12.8, 18.3, 26.7, 32.2 °C); an
  outer knot is dropped while fewer than 20 readings lie beyond it;
- an interval of the week is occupied when a regression of load on temperature (hinges at 50 and 65 °F)
  under-predicts it more than 65 % of the time; fewer than 3 occupied intervals means none;
- an interval of the week never seen in the fitting data gets no prediction (NaN), and negative predictions are 0;
- without temperature, the model is time of week only;
- optionally, public holidays count as Sundays (fitting and prediction alike), so that a holiday is expected to
  look like one instead of showing as a drop. Off by default: the benchmark's case generation uses the plain model.

Differences, stated: RMV2.0 averages several fits weighted around moving centre dates ("timescale days");
this is one unweighted fit. Mathieu et al. (2011), the method's origin, used six equal temperature intervals over
the site's range, a single temperature slope when unoccupied, and occupancy set by hand.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from edrift.data.site import check_index

KNOTS_C = tuple((f - 32) * 5 / 9 for f in (40, 55, 65, 80, 90))
OCCUPANCY_HINGES_C = ((50 - 32) * 5 / 9, (65 - 32) * 5 / 9)
OCCUPIED_SHARE = 0.65
MIN_OCCUPIED_INTERVALS = 3
MIN_BEYOND_KNOT = 20
MINUTES_PER_WEEK = 7 * 24 * 60


Holidays = Callable[[int], frozenset[date]]
"""year -> the public holidays of that year"""


def day_of_week(local: pd.DatetimeIndex, holidays: Holidays | None = None) -> np.ndarray:
    """0 = Monday ... 6 = Sunday, with public holidays counted as Sundays when a calendar is given."""
    days = local.day_of_week.to_numpy().copy()
    if holidays is not None:
        dates = local.normalize().tz_localize(None)
        off = {pd.Timestamp(d) for year in set(dates.year) for d in holidays(int(year))}
        days[np.asarray(dates.isin(list(off)))] = 6
    return days


def interval_of_week(local: pd.DatetimeIndex, interval: pd.Timedelta, holidays: Holidays | None = None) -> np.ndarray:
    """0 = the first interval of Monday 00:00 local time."""
    minutes = day_of_week(local, holidays) * 1440 + local.hour.to_numpy() * 60 + local.minute.to_numpy()
    return (minutes // int(interval / pd.Timedelta(minutes=1))).astype(int)


def temperature_segments(temp: np.ndarray, knots: tuple[float, ...]) -> np.ndarray:
    """(n, len(knots) + 1): the part of each temperature in each segment; the parts sum back to the temperature."""
    t = np.asarray(temp, dtype=float)
    out = np.zeros((len(t), len(knots) + 1))
    out[:, 0] = np.minimum(t, knots[0])
    for j in range(1, len(knots)):
        out[:, j] = np.clip(t - knots[j - 1], 0.0, knots[j] - knots[j - 1])
    out[:, -1] = np.maximum(t - knots[-1], 0.0)
    return out


def trim_knots(temp: np.ndarray, knots: tuple[float, ...]) -> tuple[float, ...]:
    """Drop outer knots with fewer than 20 readings beyond them, keeping at least one (RMV2.0's rule)."""
    kept = list(knots)
    while len(kept) > 1 and np.count_nonzero(temp > kept[-1]) < MIN_BEYOND_KNOT:
        kept.pop()
    while len(kept) > 1 and np.count_nonzero(temp < kept[0]) < MIN_BEYOND_KNOT:
        kept.pop(0)
    return tuple(kept)


def occupancy(load: np.ndarray, temp: np.ndarray, slot: np.ndarray, n_slots: int) -> np.ndarray:
    """One boolean per interval of the week: True where a load ~ temperature fit leaves positive residuals > 65 %."""
    low, high = OCCUPANCY_HINGES_C
    x = np.column_stack([np.ones(len(temp)), np.minimum(temp - low, 0.0), np.maximum(temp - high, 0.0)])
    coef, *_ = np.linalg.lstsq(x, load, rcond=None)
    above = (load - x @ coef) > 0
    seen = np.bincount(slot, minlength=n_slots)
    occupied = np.bincount(slot, weights=above, minlength=n_slots) > OCCUPIED_SHARE * seen
    return occupied if occupied.sum() >= MIN_OCCUPIED_INTERVALS else np.zeros(n_slots, dtype=bool)


@dataclass(frozen=True)
class ModeFit:
    slots: np.ndarray
    """intervals of the week this fit covers (those seen in the fitting data)"""
    level: np.ndarray
    """one coefficient per covered interval"""
    slopes: np.ndarray
    """one per temperature segment (empty without temperature)"""


@dataclass(frozen=True)
class TowtModel:
    local_tz: str
    interval: pd.Timedelta
    knots: tuple[float, ...] | None
    """None: time-of-week model without temperature"""
    occupied: np.ndarray
    modes: tuple[ModeFit, ...]
    n_obs: int
    holidays: Holidays | None = None

    @property
    def n_params(self) -> int:
        return sum(len(m.level) + len(m.slopes) for m in self.modes)

    def predict(self, index: pd.DatetimeIndex, temp: np.ndarray | None = None) -> np.ndarray:
        """index: UTC, like the fitting data. NaN where temperature is missing or the interval was never seen."""
        if len(index) > 1:
            check_index(index, self.interval)  # a 15-minute index on an hourly model would be silently 4x off
        slot = interval_of_week(index.tz_convert(self.local_tz), self.interval, self.holidays)
        out = np.full(len(index), np.nan)
        if self.knots is not None:
            if temp is None:
                raise ValueError("this model needs temperature")
            t = np.asarray(temp, dtype=float)
            segments = temperature_segments(np.nan_to_num(t), self.knots)
            usable = ~np.isnan(t)
        else:
            segments = np.zeros((len(index), 0))
            usable = np.ones(len(index), dtype=bool)
        for mode in self.modes:
            position = np.full(len(self.occupied), -1)
            position[mode.slots] = np.arange(len(mode.slots))
            rows = usable & (position[slot] >= 0)
            out[rows] = mode.level[position[slot[rows]]] + segments[rows] @ mode.slopes
        return np.where(out < 0, 0.0, out)


def _fit_mode(slot: np.ndarray, segments: np.ndarray, load: np.ndarray, n_slots: int) -> ModeFit:
    slots = np.unique(slot)
    position = np.full(n_slots, -1)
    position[slots] = np.arange(len(slots))
    x = np.zeros((len(load), len(slots) + segments.shape[1]))
    x[np.arange(len(load)), position[slot]] = 1.0
    x[:, len(slots) :] = segments
    coef, *_ = np.linalg.lstsq(x, load, rcond=None)
    return ModeFit(slots=slots, level=coef[: len(slots)], slopes=coef[len(slots) :])


def fit_towt(
    load: pd.Series, local_tz: str, temp: pd.Series | None = None, holidays: Holidays | None = None
) -> TowtModel:
    """load (and temp) on a regular UTC DatetimeIndex; local_tz sets the interval of the week."""
    index = load.index
    assert isinstance(index, pd.DatetimeIndex)
    if len(index) < 2:
        raise ValueError("TOWT needs a regular index of at least two readings")
    interval = pd.Timedelta(np.median(np.asarray(index[1:] - index[:-1])))
    check_index(index, interval)  # pass every interval, NaN rows included, not only the rows with readings
    step_minutes = int(interval / pd.Timedelta(minutes=1))
    if step_minutes <= 0 or MINUTES_PER_WEEK % step_minutes:
        raise ValueError(f"interval {interval} does not divide a week")
    n_slots = MINUTES_PER_WEEK // step_minutes
    y = load.to_numpy(dtype=float)
    t = temp.to_numpy(dtype=float) if temp is not None else np.zeros(len(y))
    if temp is not None and np.isnan(t).all():
        raise ValueError("temperature is entirely missing; fit without it (temp=None) for a time-of-week model")
    known = ~np.isnan(y) & ~np.isnan(t)
    if known.sum() < 2 * n_slots:
        raise ValueError(f"TOWT needs at least two weeks of readings, got {int(known.sum())}")
    slot = interval_of_week(index[known].tz_convert(local_tz), interval, holidays)
    y, t = y[known], t[known]

    if temp is None:
        only = _fit_mode(slot, np.zeros((len(y), 0)), y, n_slots)
        return TowtModel(local_tz, interval, None, np.zeros(n_slots, dtype=bool), (only,), len(y), holidays)
    knots = trim_knots(t, KNOTS_C)
    segments = temperature_segments(t, knots)
    occupied = occupancy(y, t, slot, n_slots)
    by_mode = (occupied[slot], ~occupied[slot])
    modes = tuple(_fit_mode(slot[rows], segments[rows], y[rows], n_slots) for rows in by_mode if rows.any())
    return TowtModel(local_tz, interval, knots, occupied, modes, len(y), holidays)
