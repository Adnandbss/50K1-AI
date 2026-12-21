"""Is the meter telling the truth? Reading problems over a period, apart from consumption changes."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from edrift.analysis.workspace import Workspace, rounded
from edrift.data.quality import IssueKind, assess

UNIT_RATIO = 20.0
HOUR_RATIO = 10.0
MIN_EXPECTED_SHARE = 0.01
MAX_ISSUES = 15


class MeterIssue(BaseModel):
    kind: IssueKind | str
    start: str
    end: str
    hours: float
    detail: str


class MeterChecks(BaseModel):
    period: str
    missing_share: float | None
    issues: list[MeterIssue] = Field(description="first 15 issues, in time order")
    counts: dict[str, int]
    days_far_off_reference: int = Field(
        description=f"days whose energy is over {UNIT_RATIO:g} times, or under 1/{UNIT_RATIO:g} of, the expected energy"
    )
    longest_identical_run_hours: float = Field(description="longest run of identical non-zero readings")
    readings_far_above_reference: int = Field(
        description=f"readings over {HOUR_RATIO:g} times what the reference expects at that hour (spikes, unit slips)"
    )


def meter_checks(ws: Workspace, start: date | None = None, end: date | None = None) -> MeterChecks:
    """Gaps, stuck values, zero runs, negative values, spikes, and days far off the reference (unit slips)."""
    window = ws.pick(start, end)
    rows = window.mask(ws.index)
    part = ws.load[rows]
    report = assess(part, ws.site.interval)
    fmt = "%Y-%m-%d %H:%M"
    hours = ws.site.interval / pd.Timedelta(hours=1)
    issues = [
        MeterIssue(kind=i.kind, start=pd.Timestamp(i.start).tz_convert(ws.tz).strftime(fmt),
                   end=pd.Timestamp(i.end).tz_convert(ws.tz).strftime(fmt), hours=round(i.n_points * hours, 2),
                   detail=i.detail)
        for i in report.issues[:MAX_ISSUES]
    ]  # fmt: skip
    frame = pd.DataFrame({"a": part.to_numpy(), "e": ws.expected[rows].to_numpy()}, index=ws.local[rows].normalize())
    daily = frame.groupby(level=0).sum(min_count=1).dropna()
    ratio = (daily["a"] / daily["e"]).replace([np.inf, -np.inf], np.nan).dropna()
    far = int(((ratio > UNIT_RATIO) | (ratio < 1 / UNIT_RATIO)).sum())
    expected = ws.expected[rows]
    floor = MIN_EXPECTED_SHARE * float(expected.mean()) if expected.notna().any() else np.inf  # no ratio to ~0
    values = part.to_numpy()
    same = np.r_[False, (values[1:] == values[:-1]) & (values[1:] != 0) & ~np.isnan(values[1:])]
    longest, run = 0, 0
    for flag in same:
        run = run + 1 if flag else 0
        longest = max(longest, run)
    return MeterChecks(
        period=ws.describe(window),
        missing_share=rounded(1 - report.coverage, 3),
        issues=issues,
        counts={kind: report.count(kind) for kind in ("gap", "stuck", "zero_run", "negative", "spike")},
        days_far_off_reference=far,
        longest_identical_run_hours=round((longest + 1) * hours if longest else 0.0, 2),
        readings_far_above_reference=int((part > HOUR_RATIO * expected.clip(lower=floor)).sum()),
    )
