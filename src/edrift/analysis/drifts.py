"""Drift episodes and the overall comparison of a period with what the reference expects."""

from __future__ import annotations

from datetime import date

import numpy as np
from pydantic import BaseModel, Field

from edrift.analysis.workspace import Window, Workspace, rounded
from edrift.drift.detect import analyse
from edrift.drift.hourly import daily_sums, robust_daily_error


class EpisodeSummary(BaseModel):
    start: date
    end: date
    days: int
    direction: str = Field(description="over: more than expected; under: less")
    gap_kwh: float | None
    gap_share: float | None = Field(description="gap over expected energy in the episode")
    z_max: float | None
    still_running: bool


class DriftList(BaseModel):
    reference_period: str
    daily_error: float | None = Field(description="typical relative daily error of the reference model")
    episodes: list[EpisodeSummary]
    rule: str


def list_drifts(ws: Workspace) -> DriftList:
    """Daily drift episodes from the end of the reference period to the end of the data."""
    rows_ref = ws.reference.mask(ws.index)
    error = robust_daily_error(daily_sums(ws.load[rows_ref], ws.expected[rows_ref], ws.tz))
    after = np.asarray(ws.index >= ws.reference.end)
    daily = daily_sums(ws.load[after], ws.expected[after], ws.tz)
    drift = analyse(ws.meter_name, daily.days, daily.actual, daily.reference, error)
    last = drift.last_compared
    episodes = [
        EpisodeSummary(
            start=e.start.date(), end=e.end.date(), days=e.n_periods, direction=e.direction, gap_kwh=rounded(e.gap),
            gap_share=rounded(e.share, 3), z_max=rounded(e.z_max), still_running=e.last == last,
        )
        for e in drift.episodes
    ]  # fmt: skip
    return DriftList(
        reference_period=ws.describe(ws.reference),
        daily_error=rounded(error, 3) if error else None,
        episodes=episodes,
        rule="z = (actual - expected) / expected / daily error; an episode is 3+ consecutive days on one side "
        "at |z| >= 1, or one day at |z| >= 3",
    )


class PeriodComparison(BaseModel):
    period: str
    days_compared: int
    actual_kwh: float | None
    expected_kwh: float | None = Field(description="what the reference model expects with the actual weather")
    gap_kwh: float | None
    gap_share: float | None
    days_above: int = Field(description="days with z >= 2")
    days_below: int = Field(description="days with z <= -2")
    mean_temp_c: float | None
    overlaps_reference: bool = Field(
        description="the period shares days with the reference period the model was fitted on: its gap is smaller "
        "than on unseen data"
    )
    before: str = Field(description="the same number of days just before the period")
    actual_change_vs_before: float | None = Field(description="relative change of actual energy against `before`")
    expected_change_vs_before: float | None = Field(
        description="relative change the reference model expects against `before` (weather and calendar)"
    )


def compare_period(ws: Workspace, start: date | None = None, end: date | None = None) -> PeriodComparison:
    """Actual against expected energy over a period, and the change against the days just before it."""
    window = ws.pick(start, end)
    rows = window.mask(ws.index)
    daily = daily_sums(ws.load[rows], ws.expected[rows], ws.tz)
    known = ~np.isnan(daily.actual) & ~np.isnan(daily.reference)
    rows_ref = ws.reference.mask(ws.index)
    error = robust_daily_error(daily_sums(ws.load[rows_ref], ws.expected[rows_ref], ws.tz))
    z = (daily.actual[known] - daily.reference[known]) / daily.reference[known] / error if error else np.array([])
    length = window.end - window.start
    before = Window(window.start - length, window.start, "before")
    rows_before = before.mask(ws.index)
    actual, expected = float(np.nansum(daily.actual[known])), float(np.nansum(daily.reference[known]))

    def change(series_now: float, series_before: float) -> float | None:
        return rounded(series_now / series_before - 1, 3) if series_before > 0 and rows_before.any() else None

    both = ws.load.notna() & ws.expected.notna()
    now_mean_a = ws.load[rows & both].mean()
    now_mean_e = ws.expected[rows & both].mean()
    before_mean_a = ws.load[rows_before & both].mean()
    before_mean_e = ws.expected[rows_before & both].mean()
    return PeriodComparison(
        period=ws.describe(window),
        days_compared=int(known.sum()),
        actual_kwh=rounded(actual, 1),
        expected_kwh=rounded(expected, 1),
        gap_kwh=rounded(actual - expected, 1),
        gap_share=rounded((actual - expected) / expected, 3) if expected > 0 else None,
        days_above=int((z >= 2).sum()),
        days_below=int((z <= -2).sum()),
        mean_temp_c=rounded(ws.temp[rows].mean(), 1),
        overlaps_reference=ws.overlaps_reference(window),
        before=ws.describe(before) if rows_before.any() else "no data",
        actual_change_vs_before=change(now_mean_a, before_mean_a),
        expected_change_vs_before=change(now_mean_e, before_mean_e),
    )
