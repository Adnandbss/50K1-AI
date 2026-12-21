"""Fault injection into real hourly series, with the ground truth recorded.

Each fault is a change an energy manager meets in practice, expressed at meter level. Sizes are taken from the
building's own baseline (its typical load by hour of the week, its occupied hours, its heating slope), so the same
fault is as plausible in a kindergarten as in a school:

- night_baseload: equipment left on, a constant extra load in unoccupied hours;
- schedule_shift: the building starts earlier or stops later by 1 to 3 hours on every day it is occupied;
- weekend_operation: weekends run like weekdays, in part or in full;
- heating_sensitivity: a set point raised, so the load grows faster as it gets colder (below 15 °C);
- step_change: a permanent rise at all hours;
- meter_fault: a reading problem, not a consumption change: stuck value, zeros, one spike, or a unit slip (x1000);
- non_routine_event: a real closure, occupied hours fall to unoccupied level for some days (not a fault);
- weather, no_fault: nothing is injected; the window is chosen so that weather alone, or nothing, explains it.

Persistent faults run from their start to the end of the data; meter faults and closures have an end.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel

Cause = Literal[
    "night_baseload",
    "schedule_shift",
    "weekend_operation",
    "heating_sensitivity",
    "step_change",
    "meter_fault",
    "non_routine_event",
    "weather",
    "no_fault",
]
FAULTS: tuple[Cause, ...] = (
    "night_baseload",
    "schedule_shift",
    "weekend_operation",
    "heating_sensitivity",
    "step_change",
    "meter_fault",
)
EXPLAINED: tuple[Cause, ...] = ("non_routine_event", "weather", "no_fault")
HEATING_BASE_C = 15.0
HOURS = 168


class FaultSpec(BaseModel):
    cause: Cause
    subtype: str | None = None
    start: datetime
    end: datetime | None = None
    """None: still running at the end of the data"""
    params: dict[str, float] = {}


@dataclass(frozen=True)
class SiteProfile:
    """What the injector needs to know about the building, learned from its baseline period only."""

    local_tz: str
    typical: np.ndarray
    """168 median loads by hour of the week (kWh per hour)"""
    occupied: np.ndarray
    """168 booleans"""
    heating_slope: float
    """kWh per hour per °C below 15 °C, from daily means"""

    @property
    def unoccupied_level(self) -> float:
        return float(np.nanmedian(self.typical[~self.occupied])) if (~self.occupied).any() else 0.0


def hour_of_week(index: pd.DatetimeIndex, local_tz: str) -> np.ndarray:
    local = index.tz_convert(local_tz)
    return (local.day_of_week.to_numpy() * 24 + local.hour.to_numpy()).astype(int)


def site_profile(load: pd.Series, temp: pd.Series, occupied: np.ndarray, local_tz: str) -> SiteProfile:
    """load and temp over the baseline period only; occupied from the baseline TOWT model (168 hourly slots)."""
    index = pd.DatetimeIndex(load.index)
    slot = hour_of_week(index, local_tz)
    typical = pd.Series(load.to_numpy()).groupby(slot).median().reindex(range(HOURS)).to_numpy()
    day = index.tz_convert(local_tz).tz_localize(None).normalize()
    frame = pd.DataFrame({"load": load.to_numpy(), "temp": temp.to_numpy()}, index=day)
    hours = frame.groupby(level=0)["load"].size()
    complete = hours.index[hours >= 23]  # whole local days only (23 or 25 h when clocks change)
    daily = frame.groupby(level=0).mean().loc[complete].dropna()
    hdd = np.maximum(0.0, HEATING_BASE_C - daily["temp"].to_numpy())
    slope = 0.0
    if (hdd > 0).sum() >= 30:
        # day-of-week terms keep the weekday/weekend difference out of the heating slope; they cannot help when
        # temperature itself follows the week, which a year of real weather does not
        dow = pd.DatetimeIndex(daily.index).day_of_week.to_numpy()
        x = np.column_stack([hdd, np.eye(7)[dow]])
        slope = float(np.linalg.lstsq(x, daily["load"].to_numpy(), rcond=None)[0][0])
    return SiteProfile(local_tz=local_tz, typical=typical, occupied=occupied, heating_slope=max(0.0, slope))


def _shift_delta(profile: SiteProfile, hours: int, earlier: bool) -> np.ndarray:
    delta = np.zeros(HOURS)
    for day in range(7):
        occ = np.flatnonzero(profile.occupied[day * 24 : day * 24 + 24])
        if not occ.size:
            continue
        edge = occ[0] if earlier else occ[-1]
        level = profile.typical[day * 24 + edge]
        span = range(max(0, edge - hours), edge) if earlier else range(edge + 1, min(24, edge + 1 + hours))
        for hour in span:
            delta[day * 24 + hour] = max(0.0, level - profile.typical[day * 24 + hour])
    return delta


def _weekend_delta(profile: SiteProfile, share: float) -> np.ndarray:
    weekday = profile.typical[: 5 * 24].reshape(5, 24).mean(axis=0)
    delta = np.zeros(HOURS)
    for day in (5, 6):
        hours = slice(day * 24, day * 24 + 24)
        delta[hours] = share * np.maximum(0.0, weekday - profile.typical[hours])
    return delta


def inject(load: pd.Series, temp: pd.Series, spec: FaultSpec, profile: SiteProfile) -> pd.Series:
    """The load with the fault applied. Readings outside [start, end) are untouched. Consumption faults leave missing
    readings missing; meter faults replace readings, missing ones included (a stuck or zeroed meter reports values)."""
    index = pd.DatetimeIndex(load.index)
    y = load.to_numpy(dtype=float).copy()
    start = pd.Timestamp(spec.start)
    window = index >= start
    if spec.end is not None:
        window &= index < pd.Timestamp(spec.end)
    slot = hour_of_week(index, profile.local_tz)
    p = spec.params
    match spec.cause:
        case "night_baseload":
            add = np.where(~profile.occupied[slot], p["share"] * profile.unoccupied_level, 0.0)
            y[window] += add[window]
        case "schedule_shift":
            y[window] += _shift_delta(profile, int(p["hours"]), spec.subtype == "earlier_start")[slot][window]
        case "weekend_operation":
            y[window] += _weekend_delta(profile, p["share"])[slot][window]
        case "heating_sensitivity":
            hdd = np.maximum(0.0, HEATING_BASE_C - temp.to_numpy(dtype=float))
            y[window] += np.nan_to_num(p["share"] * profile.heating_slope * hdd)[window]
        case "step_change":
            y[window] *= 1 + p["share"]
        case "meter_fault":
            y = _meter_fault(y, window, spec)
        case "non_routine_event":
            sunday = profile.typical[6 * 24 : 7 * 24]
            hour = slot % 24
            ratio = np.divide(sunday[hour], profile.typical[slot], out=np.ones(len(y)), where=profile.typical[slot] > 0)
            closed = window & profile.occupied[slot]
            y[closed] *= np.minimum(1.0, ratio[closed])
        case "weather" | "no_fault":
            pass
    return pd.Series(y, index=index, name=load.name)


def _meter_fault(y: np.ndarray, window: np.ndarray, spec: FaultSpec) -> np.ndarray:
    rows = np.flatnonzero(window)
    if not rows.size:
        return y
    match spec.subtype:
        case "stuck":
            before = y[: rows[0]][~np.isnan(y[: rows[0]])]
            y[rows] = before[-1] if before.size else y[rows[0]]
        case "zero":
            y[rows] = 0.0
        case "spike":
            y[rows[0]] = y[rows[0]] * spec.params["factor"]
        case "unit_error":
            y[rows] = y[rows] * 1000.0
        case _:
            raise ValueError(f"unknown meter fault {spec.subtype!r}")
    return y
