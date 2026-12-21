"""How the load depends on cold, before and during the period, and whether the gap grows with cold.

A raised set point makes the load grow faster as it gets colder: the gap to the reference grows with heating
degree-days. A step change adds a fixed share at all hours: the gap grows with cold too, but only because the load
does. Comparing two shares tells them apart: the share of the reference heating slope that the gap adds
(`slope_share`) and the share of energy it adds (`gap_share`). They are about equal for a uniform change; the slope
share is well above the energy share when the change grows with cold. Over a short or cold-only period the slopes
are noisy: their standard errors say how much. Weather alone moves the expected load, not the gap.

A few winter weeks rarely span enough temperatures for a slope, so the daily gap is also set against three simple
shapes, each with one free size: a constant amount, a share of the expected load, an amount per degree-day. The shape
that leaves least unexplained is a clue, not a proof: on 30 heating faults of the train cases the cold came first 16
times, against 2 of 30 step changes in proportion to the load and 6 of 30 of constant power.
"""

from __future__ import annotations

from datetime import date
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from edrift.analysis.workspace import Window, Workspace, rounded

HEATING_BASE_C = 15.0
MIN_DAYS = 14


Shape = Literal["constant", "load", "cold"]


class Slope(BaseModel):
    value: float | None
    standard_error: float | None
    days: int


def _daily(ws: Workspace, window: Window) -> pd.DataFrame:
    rows = window.mask(ws.index)
    frame = pd.DataFrame(
        {"a": ws.load.to_numpy(), "e": ws.expected.to_numpy(), "t": ws.temp.to_numpy()}, index=ws.local.normalize()
    )[rows]
    daily = frame.groupby(level=0).agg(a=("a", "mean"), e=("e", "mean"), t=("t", "mean"), n=("a", "count")).dropna()
    daily = daily[daily["n"] >= 20]
    daily["hdd"] = np.maximum(0.0, HEATING_BASE_C - daily["t"])
    daily["dow"] = pd.DatetimeIndex(daily.index).day_of_week
    return daily


def _slope(y: np.ndarray, hdd: np.ndarray, dow: np.ndarray | None) -> Slope:
    """OLS slope of y on HDD (with day-of-week intercepts when given), and its standard error."""
    n = len(y)
    if n < MIN_DAYS or np.ptp(hdd) < 2.0:
        return Slope(value=None, standard_error=None, days=n)
    columns = [hdd] + ([np.eye(7)[dow][:, d] for d in np.unique(dow)] if dow is not None else [np.ones(n)])
    x = np.column_stack(columns)
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    dof = n - x.shape[1]
    if dof <= 0:
        return Slope(value=None, standard_error=None, days=n)
    s2 = float(((y - x @ coef) ** 2).sum()) / dof
    cov = s2 * np.linalg.pinv(x.T @ x)
    return Slope(value=rounded(coef[0], 3), standard_error=rounded(float(np.sqrt(cov[0, 0])), 3), days=n)


class WeatherSensitivity(BaseModel):
    period: str
    mean_temp_c: float | None
    mean_temp_c_before: float | None = Field(description="the same number of days just before the period")
    reference_slope: Slope = Field(description="kWh per hour per degree-day below 15 °C, reference period")
    period_slope: Slope = Field(description="the same, fitted on the period alone (noisy on few or mild days)")
    gap_vs_cold: Slope = Field(description="daily gap (kWh per hour) against degree-days, in the period")
    relative_gap_vs_cold: Slope = Field(description="daily gap over expected against degree-days, in the period")
    gap_share: float | None = Field(description="gap over expected energy in the period")
    slope_share: float | None = Field(
        description="gap_vs_cold over the reference slope: about gap_share for a uniform change, above it when the "
        "change grows with cold. None when the reference slope is not clearly positive (building barely heated by "
        "this meter)"
    )
    slope_share_standard_error: float | None = Field(description="compare the two shares against this uncertainty")
    best_shape: Shape | None = Field(
        description="which simple shape explains the daily gap best: constant (the same amount every day), load (a "
        "share of the expected load) or cold (an amount per degree-day). A clue only, to weigh by how far apart the "
        "three unexplained shares are; it means nothing when all three are near 1"
    )
    unexplained_share_constant: float | None = Field(
        description="part of the daily gap the constant shape leaves unexplained, 0 (none) to 1 (all of it)"
    )
    unexplained_share_load: float | None
    unexplained_share_cold: float | None


def _shapes(gap: np.ndarray, expected: np.ndarray, hdd: np.ndarray) -> dict[Shape, float] | None:
    """For each shape, the root mean square of what it leaves of the daily gap, over that of the gap itself."""
    size = float(np.sqrt((gap**2).mean())) if len(gap) >= MIN_DAYS else 0.0
    if size == 0 or np.ptp(hdd) < 2.0:
        return None
    drivers: dict[Shape, np.ndarray] = {"constant": np.ones(len(gap)), "load": expected, "cold": hdd}
    return {
        name: float(np.sqrt(((gap - x * float(x @ gap) / float(x @ x)) ** 2).mean())) / size
        for name, x in drivers.items()
    }


def weather_sensitivity(ws: Workspace, start: date | None = None, end: date | None = None) -> WeatherSensitivity:
    """Heating slope before and during the period, and how the gap to the reference moves with cold."""
    window = ws.pick(start, end)
    now, ref = _daily(ws, window), _daily(ws, ws.reference)
    before = Window(window.start - (window.end - window.start), window.start, "before")
    temp_before = ws.temp[before.mask(ws.index)].mean()
    gap = (now["a"] - now["e"]).to_numpy()
    rel = gap / now["e"].to_numpy()
    hdd = now["hdd"].to_numpy()
    reference_slope = _slope(ref["a"].to_numpy(), ref["hdd"].to_numpy(), ref["dow"].to_numpy())
    gap_slope = _slope(gap, hdd, None)
    shapes = _shapes(gap, now["e"].to_numpy(), hdd)
    expected_total = float(now["e"].sum())
    # the shares divide by the reference slope: only for a building whose load clearly grows with cold
    heated = (
        reference_slope.value is not None
        and reference_slope.standard_error is not None
        and reference_slope.value > 2 * reference_slope.standard_error
    )
    return WeatherSensitivity(
        period=ws.describe(window),
        mean_temp_c=rounded(now["t"].mean(), 1),
        mean_temp_c_before=rounded(temp_before, 1),
        reference_slope=reference_slope,
        period_slope=_slope(now["a"].to_numpy(), hdd, now["dow"].to_numpy()),
        gap_vs_cold=gap_slope,
        relative_gap_vs_cold=_slope(rel, hdd, None),
        gap_share=rounded(float(gap.sum()) / expected_total, 3) if expected_total > 0 else None,
        slope_share=rounded(gap_slope.value / reference_slope.value, 3)  # type: ignore[operator]
        if heated and gap_slope.value is not None
        else None,
        slope_share_standard_error=rounded(gap_slope.standard_error / reference_slope.value, 3)  # type: ignore[operator]
        if heated and gap_slope.standard_error is not None
        else None,
        best_shape=min(shapes, key=lambda name: shapes[name]) if shapes else None,
        unexplained_share_constant=rounded(shapes["constant"], 3) if shapes else None,
        unexplained_share_load=rounded(shapes["load"], 3) if shapes else None,
        unexplained_share_cold=rounded(shapes["cold"], 3) if shapes else None,
    )
