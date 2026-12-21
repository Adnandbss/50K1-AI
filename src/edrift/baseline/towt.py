"""Time-of-week and temperature (TOWT) baseline for hourly or sub-hourly loads (Mathieu et al., LBNL, 2011).

load = a[time of week] + piecewise-linear f_occupancy(temperature)

- one coefficient per hour of the week (168), in the site's local time, so schedules show up as they are run;
- temperature enters through 6 segments split at fixed knots (4.4, 12.8, 18.3, 26.7, 32.2 °C, the original
  40/55/65/80/90 °F), with separate slopes for occupied and unoccupied hours;
- an hour of the week counts as occupied when a load-vs-temperature line under-predicts it more than 65 % of the
  time (the original rule): occupied hours sit above what the weather alone explains.

Fitted by least squares on rows where both load and temperature are known. Segments with too few observations are
dropped rather than fitted on noise.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

KNOTS_C = (4.4, 12.8, 18.3, 26.7, 32.2)
OCCUPIED_SHARE = 0.65
MIN_SEGMENT_HOURS = 20
HOURS_PER_WEEK = 168


def hour_of_week(local: pd.DatetimeIndex) -> np.ndarray:
    """0 = Monday 00:00-00:59, 167 = Sunday 23:00-23:59 (sub-hourly readings share their hour)."""
    return (local.day_of_week.to_numpy() * 24 + local.hour.to_numpy()).astype(int)


def temperature_segments(temp: np.ndarray, knots: tuple[float, ...] = KNOTS_C) -> np.ndarray:
    """(n, len(knots) + 1): the part of each temperature in each segment; the parts sum back to the temperature."""
    t = np.asarray(temp, dtype=float)
    edges = (-np.inf, *knots, np.inf)
    out = np.zeros((len(t), len(knots) + 1))
    for j in range(len(knots) + 1):
        low, high = edges[j], edges[j + 1]
        if j == 0:
            out[:, j] = np.minimum(t, high)
        elif j == len(knots):
            out[:, j] = np.maximum(t - low, 0.0)
        else:
            out[:, j] = np.clip(t - low, 0.0, high - low)
    return out


def occupancy(load: np.ndarray, temp: np.ndarray, how: np.ndarray) -> np.ndarray:
    """168 booleans: True where a load ~ temperature line leaves positive residuals more than 65 % of the time."""
    slope, intercept = np.polyfit(temp, load, 1)
    above = load - (intercept + slope * temp) > 0
    share = np.bincount(how, weights=above, minlength=HOURS_PER_WEEK) / np.maximum(
        1, np.bincount(how, minlength=HOURS_PER_WEEK)
    )
    return share > OCCUPIED_SHARE


@dataclass(frozen=True)
class TowtModel:
    occupied: np.ndarray
    """168 booleans"""
    columns: list[str]
    coefficients: np.ndarray
    knots: tuple[float, ...]
    n_obs: int

    @property
    def n_params(self) -> int:
        return len(self.coefficients)

    def design(self, local: pd.DatetimeIndex, temp: np.ndarray) -> np.ndarray:
        return _design(hour_of_week(local), np.asarray(temp, dtype=float), self.occupied, self.knots)[:, self._keep]

    @property
    def _keep(self) -> np.ndarray:
        return np.array([_ALL_COLUMNS.index(c) for c in self.columns])

    def predict(self, local: pd.DatetimeIndex, temp: np.ndarray) -> np.ndarray:
        """NaN where the temperature is missing."""
        temp = np.asarray(temp, dtype=float)
        out = np.full(len(temp), np.nan)
        known = ~np.isnan(temp)
        out[known] = self.design(local[known], temp[known]) @ self.coefficients
        return out


_SEGMENTS = len(KNOTS_C) + 1
_ALL_COLUMNS = [f"tow_{h}" for h in range(HOURS_PER_WEEK)] + [
    f"{mode}_t{j}" for mode in ("occ", "unocc") for j in range(_SEGMENTS)
]


def _design(how: np.ndarray, temp: np.ndarray, occupied: np.ndarray, knots: tuple[float, ...]) -> np.ndarray:
    n = len(how)
    x = np.zeros((n, HOURS_PER_WEEK + 2 * _SEGMENTS))
    x[np.arange(n), how] = 1.0
    segments = temperature_segments(temp, knots)
    occ = occupied[how]
    x[occ, HOURS_PER_WEEK : HOURS_PER_WEEK + _SEGMENTS] = segments[occ]
    x[~occ, HOURS_PER_WEEK + _SEGMENTS :] = segments[~occ]
    return x


def fit_towt(load: pd.Series, temp: pd.Series, local_tz: str, knots: tuple[float, ...] = KNOTS_C) -> TowtModel:
    """load and temp share a UTC DatetimeIndex; local_tz sets the hour of the week."""
    index = load.index
    assert isinstance(index, pd.DatetimeIndex)
    y = load.to_numpy(dtype=float)
    t = temp.to_numpy(dtype=float)
    known = ~np.isnan(y) & ~np.isnan(t)
    if known.sum() < HOURS_PER_WEEK * 2:
        raise ValueError(f"TOWT needs at least two weeks of load and temperature, got {int(known.sum())} readings")
    local = index[known].tz_convert(local_tz)
    how = hour_of_week(local)
    occupied = occupancy(y[known], t[known], how)
    x = _design(how, t[known], occupied, knots)
    # a temperature segment gets a slope only if enough hours of that mode fall inside it
    segment_of = np.digitize(t[known], knots)
    occ_rows = occupied[how]
    populated = np.concatenate(
        [
            np.bincount(segment_of[occ_rows], minlength=_SEGMENTS) >= MIN_SEGMENT_HOURS,
            np.bincount(segment_of[~occ_rows], minlength=_SEGMENTS) >= MIN_SEGMENT_HOURS,
        ]
    )
    seen = np.bincount(how, minlength=HOURS_PER_WEEK) > 0
    keep = np.concatenate([seen, populated])
    coefficients, *_ = np.linalg.lstsq(x[:, keep], y[known], rcond=None)
    return TowtModel(
        occupied=occupied,
        columns=[c for c, k in zip(_ALL_COLUMNS, keep, strict=True) if k],
        coefficients=coefficients,
        knots=knots,
        n_obs=int(known.sum()),
    )
