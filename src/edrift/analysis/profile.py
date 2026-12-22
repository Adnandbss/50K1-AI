"""Where in the day and the week the load, and its gap to the reference, sits.

Each tool compares the period with what the reference model expects over the same hours with the actual weather
(the gap is what weather and calendar do not explain), and with what the building actually used in its reference
period (how it ran before).
"""

from __future__ import annotations

from datetime import date
from weakref import WeakKeyDictionary

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from edrift.analysis.calendar import DAY_TYPES, DayType
from edrift.analysis.workspace import Workspace, rounded

MIN_GAP_TO_SPLIT = 0.01


def _by_hour(values: pd.Series, rows: np.ndarray, hours: np.ndarray) -> list[float | None]:
    means = pd.Series(values.to_numpy()[rows]).groupby(hours[rows]).mean()
    return [rounded(means.get(h, np.nan), 2) for h in range(24)]


class DayProfile(BaseModel):
    day_type: DayType
    days: int
    actual: list[float | None] = Field(description="mean kWh per hour, hours 0 to 23 local time, in the period")
    expected: list[float | None] = Field(description="what the reference model expects for the same hours")
    reference_actual: list[float | None] = Field(description="mean kWh per hour on the same day type, reference period")


class LoadProfile(BaseModel):
    period: str
    reference_period: str
    profiles: list[DayProfile]


def load_profile(ws: Workspace, start: date | None = None, end: date | None = None) -> LoadProfile:
    """Mean hourly load by day type (working day, Saturday, Sunday or holiday)."""
    window = ws.pick(start, end)
    rows, ref = window.mask(ws.index), ws.reference.mask(ws.index)
    hours = ws.local.hour.to_numpy()
    days = ws.local.normalize()
    profiles = []
    for kind in DAY_TYPES:
        is_kind = ws.day_type == kind
        here = rows & is_kind
        if not here.any():
            continue
        profiles.append(DayProfile(
            day_type=kind, days=int(pd.Index(days[here]).nunique()),
            actual=_by_hour(ws.load, here, hours), expected=_by_hour(ws.expected, here, hours),
            reference_actual=_by_hour(ws.load, ref & is_kind, hours),
        ))  # fmt: skip
    return LoadProfile(period=ws.describe(window), reference_period=ws.describe(ws.reference), profiles=profiles)


class GapCell(BaseModel):
    day_type: DayType
    hour: int
    mean_gap_kwh: float | None


class GapByHour(BaseModel):
    period: str
    total_gap_kwh: float | None
    share_in_occupied_hours: float | None = Field(
        description="share of the gap falling in hours the reference model counts as occupied; None when the gap "
        "is under 1 % of the expected energy, too small to split. Can exceed 1 (or be negative) when occupied and "
        "unoccupied hours move in opposite directions: read it with the two parts in kWh"
    )
    gap_kwh_occupied: float | None
    gap_kwh_unoccupied: float | None
    overlaps_reference: bool = Field(description="the period shares days with the reference period")
    share_on_working_days: float | None
    occupied_hours_per_week: int = Field(description="hours of the week the reference model counts as occupied")
    gap_per_hour_occupied: float | None = Field(description="mean gap in kWh per occupied hour")
    gap_per_hour_unoccupied: float | None = Field(description="mean gap in kWh per unoccupied hour")
    largest: list[GapCell] = Field(description="the 6 day-type and hour cells with the largest mean gap")
    by_day_type: dict[str, list[float | None]] = Field(description="mean gap per hour 0-23, by day type")


def gap_by_hour(ws: Workspace, start: date | None = None, end: date | None = None) -> GapByHour:
    """Which hours carry the gap between actual and expected load."""
    window = ws.pick(start, end)
    gap = ws.load - ws.expected
    rows = window.mask(ws.index) & gap.notna().to_numpy()
    hours = ws.local.hour.to_numpy()
    total = float(gap[rows].sum())
    occupied, working = ws.occupied, ws.day_type == "working_day"
    by_type: dict[DayType, list[float | None]] = {
        kind: _by_hour(gap, rows & (ws.day_type == kind), hours) for kind in DAY_TYPES
    }
    cells = [
        GapCell(day_type=kind, hour=h, mean_gap_kwh=v)
        for kind, values in by_type.items() for h, v in enumerate(values) if v is not None
    ]  # fmt: skip
    cells.sort(key=lambda c: -(c.mean_gap_kwh or 0.0))

    expected_total = float(ws.expected[rows].sum())

    def share(mask: np.ndarray) -> float | None:
        if expected_total <= 0 or abs(total) < MIN_GAP_TO_SPLIT * expected_total:
            return None
        return rounded(float(gap[rows & mask].sum()) / total, 3)

    return GapByHour(
        period=ws.describe(window),
        total_gap_kwh=rounded(total, 1),
        gap_kwh_occupied=rounded(float(gap[rows & occupied].sum()), 1),
        gap_kwh_unoccupied=rounded(float(gap[rows & ~occupied].sum()), 1),
        overlaps_reference=ws.overlaps_reference(window),
        share_in_occupied_hours=share(occupied),
        share_on_working_days=share(working),
        occupied_hours_per_week=int(ws.model.occupied.reshape(168, -1).any(1).sum()),
        gap_per_hour_occupied=rounded(gap[rows & occupied].mean(), 2),
        gap_per_hour_unoccupied=rounded(gap[rows & ~occupied].mean(), 2),
        largest=cells[:6],
        by_day_type={k: v for k, v in by_type.items() if any(x is not None for x in v)},
    )


class DayTypeEnergy(BaseModel):
    day_type: DayType
    days: int
    actual_kwh_per_day: float | None
    expected_kwh_per_day: float | None
    reference_kwh_per_day: float | None = Field(description="actual mean on this day type in the reference period")


class WeekdayWeekend(BaseModel):
    period: str
    by_day_type: list[DayTypeEnergy]
    weekend_to_working_ratio: float | None = Field(
        description="energy per day on Saturdays, Sundays and public holidays over working days, in the period "
        "(a week with holidays raises it without any weekend operation)"
    )
    reference_weekend_to_working_ratio: float | None


def weekday_weekend(ws: Workspace, start: date | None = None, end: date | None = None) -> WeekdayWeekend:
    """Daily energy by day type, in the period and in the reference period."""
    window = ws.pick(start, end)
    days = ws.local.normalize()
    frame = pd.DataFrame({"a": ws.load.to_numpy(), "e": ws.expected.to_numpy(), "t": ws.day_type, "d": days})

    def per_day(rows: np.ndarray) -> pd.DataFrame:
        part = frame[rows]
        daily = part.groupby(["d", "t"]).agg(a=("a", "sum"), e=("e", "sum"), n=("a", "count")).reset_index()
        daily = daily[daily["n"] >= 20]  # whole days only
        return daily.groupby("t").agg(a=("a", "mean"), e=("e", "mean"), days=("a", "size"))

    now, ref = per_day(window.mask(ws.index)), per_day(ws.reference.mask(ws.index))

    def cell(table: pd.DataFrame, kind: str, column: str) -> float:
        return float(table[column].get(kind, np.nan))

    rows = [
        DayTypeEnergy(
            day_type=kind, days=int(cell(now, kind, "days")), actual_kwh_per_day=rounded(cell(now, kind, "a"), 1),
            expected_kwh_per_day=rounded(cell(now, kind, "e"), 1),
            reference_kwh_per_day=rounded(cell(ref, kind, "a"), 1),
        )
        for kind in DAY_TYPES if kind in now.index
    ]  # fmt: skip

    def ratio(table: pd.DataFrame) -> float | None:
        weekend = [cell(table, k, "a") for k in ("saturday", "sunday_holiday") if k in table.index]
        working = cell(table, "working_day", "a")
        return rounded(float(np.mean(weekend)) / working, 3) if weekend and working > 0 else None

    return WeekdayWeekend(
        period=ws.describe(window), by_day_type=rows,
        weekend_to_working_ratio=ratio(now), reference_weekend_to_working_ratio=ratio(ref),
    )  # fmt: skip


class BaseLoad(BaseModel):
    period: str
    base_kwh_per_hour: float | None = Field(description="median over days of each day's 10th-percentile hourly load")
    reference_base_kwh_per_hour: float | None
    expected_base_kwh_per_hour: float | None = Field(description="same statistic on the reference model's expectation")
    change_vs_reference: float | None = Field(
        description="relative change of the base load against the reference period (moves with the season)"
    )
    unoccupied_mean_actual: float | None = Field(description="mean kWh per unoccupied hour in the period")
    unoccupied_mean_expected: float | None
    unoccupied_gap_share: float | None = Field(
        description="unoccupied-hour load over what the reference expects, minus 1; unlike the change against the "
        "reference period, it does not move with the season"
    )


def _daily_base(values: pd.Series, rows: np.ndarray, days: pd.DatetimeIndex) -> float:
    part = pd.Series(values.to_numpy()[rows], index=days[rows]).dropna()
    if part.empty:
        return float("nan")
    return float(part.groupby(level=0).quantile(0.1).median())


def night_baseload(ws: Workspace, start: date | None = None, end: date | None = None) -> BaseLoad:
    """The load that never goes away (night, weekends): now, in the reference period, and as expected."""
    window = ws.pick(start, end)
    rows, ref = window.mask(ws.index), ws.reference.mask(ws.index)
    days = pd.DatetimeIndex(ws.local.normalize())
    now, before, expected = (_daily_base(ws.load, rows, days), _daily_base(ws.load, ref, days),
                             _daily_base(ws.expected, rows, days))  # fmt: skip
    unocc = rows & ~ws.occupied
    return BaseLoad(
        period=ws.describe(window),
        base_kwh_per_hour=rounded(now, 2),
        reference_base_kwh_per_hour=rounded(before, 2),
        expected_base_kwh_per_hour=rounded(expected, 2),
        change_vs_reference=rounded(now / before - 1, 3) if before > 0 else None,
        unoccupied_mean_actual=rounded(ws.load[unocc].mean(), 2),
        unoccupied_mean_expected=rounded(ws.expected[unocc].mean(), 2),
        unoccupied_gap_share=rounded(ws.load[unocc].mean() / ws.expected[unocc].mean() - 1, 3)
        if ws.expected[unocc].mean() > 0
        else None,
    )


class Schedule(BaseModel):
    period: str
    working_days: int
    start_hour: float | None = Field(description="median hour the load rises past half-way between night and day level")
    stop_hour: float | None = Field(description="median hour after which it stays below that level")
    reference_start_hour: float | None
    reference_stop_hour: float | None
    start_shift_hours: float | None = Field(description="negative: starts earlier than in the reference period")
    stop_shift_hours: float | None = Field(description="positive: stops later than in the reference period")


def _onsets(values: pd.Series, rows: np.ndarray, local: pd.DatetimeIndex) -> tuple[float, float, int]:
    frame = pd.DataFrame({"v": values.to_numpy()[rows], "h": local.hour[rows], "d": local.normalize()[rows]})
    starts, stops = [], []
    for _, day in frame.groupby("d"):
        profile = day.groupby("h")["v"].mean().reindex(range(24))
        if profile.isna().sum() > 2:
            continue
        low, high = profile.quantile(0.1), profile.quantile(0.9)
        if not high > low * 1.2:  # no clear day plateau
            continue
        above = np.flatnonzero((profile >= low + 0.5 * (high - low)).to_numpy())
        starts.append(above[0])
        stops.append(above[-1] + 1)
    if not starts:
        return float("nan"), float("nan"), 0
    return float(np.median(starts)), float(np.median(stops)), len(starts)


_REFERENCE_ONSETS: WeakKeyDictionary[Workspace, tuple[float, float]] = WeakKeyDictionary()
"""the reference year does not change within a workspace: measured once, whatever the period asked"""


def _reference_onsets(ws: Workspace) -> tuple[float, float]:
    if ws not in _REFERENCE_ONSETS:
        rows = ws.reference.mask(ws.index) & (ws.day_type == "working_day")
        start, stop, _ = _onsets(ws.load, rows, ws.local)
        _REFERENCE_ONSETS[ws] = (start, stop)
    return _REFERENCE_ONSETS[ws]


def schedule_onset(ws: Workspace, start: date | None = None, end: date | None = None) -> Schedule:
    """When working days start and stop, now and in the reference period."""
    window = ws.pick(start, end)
    working = ws.day_type == "working_day"
    s_now, e_now, n = _onsets(ws.load, window.mask(ws.index) & working, ws.local)
    s_ref, e_ref = _reference_onsets(ws)
    return Schedule(
        period=ws.describe(window), working_days=n,
        start_hour=rounded(s_now, 1), stop_hour=rounded(e_now, 1),
        reference_start_hour=rounded(s_ref, 1), reference_stop_hour=rounded(e_ref, 1),
        start_shift_hours=rounded(s_now - s_ref, 1), stop_shift_hours=rounded(e_now - e_ref, 1),
    )  # fmt: skip
