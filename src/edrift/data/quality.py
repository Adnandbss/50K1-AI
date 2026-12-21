"""Data-quality checks on one meter series: gaps, stuck values, zero runs, negative values and spikes.

Nothing is corrected here. Each finding is reported with its time span so that the baseline can exclude it,
the agent can cite it, and a person can check the meter. Thresholds are expressed in time, not in points,
so the same rules hold at 15-minute and hourly resolution.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

IssueKind = Literal["gap", "stuck", "zero_run", "negative", "spike"]


class QualityRules(BaseModel):
    min_gap: pd.Timedelta = Field(default=pd.Timedelta(hours=1), description="shortest missing span reported")
    # 24 h, not 6: Drammen meters are rounded to 1 kWh, so a flat night load repeats the same value for
    # 6-11 h on most buildings (4,744 such runs over the 51 series, tools/count_flat_runs.py).
    # A whole day, occupied hours included, is not normal.
    min_stuck: pd.Timedelta = Field(default=pd.Timedelta(hours=24), description="identical non-zero values")
    min_zero_run: pd.Timedelta = Field(default=pd.Timedelta(hours=6), description="consecutive zeros")
    spike_factor: float = Field(default=5.0, description="a spike exceeds this multiple of the series' 99th percentile")

    model_config = {"arbitrary_types_allowed": True}


class QualityIssue(BaseModel):
    kind: IssueKind
    start: datetime
    end: datetime = Field(description="start of the last affected interval")
    n_points: int
    detail: str


class QualityReport(BaseModel):
    series: str
    n_points: int
    coverage: float = Field(description="share of intervals with a reading")
    issues: list[QualityIssue]

    def count(self, kind: IssueKind) -> int:
        return sum(1 for i in self.issues if i.kind == kind)

    def mask(self, index: pd.Index, kinds: tuple[IssueKind, ...] = ("stuck", "negative", "spike")) -> pd.Series:
        """True where a reading falls inside a reported issue of the given kinds; used to exclude it from fitting."""
        flagged = pd.Series(False, index=index)
        for issue in self.issues:
            if issue.kind in kinds:
                flagged.loc[pd.Timestamp(issue.start) : pd.Timestamp(issue.end)] = True
        return flagged


def _runs(flags: np.ndarray) -> list[tuple[int, int]]:
    """Inclusive (first, last) positions of each run of True."""
    if not flags.any():
        return []
    padded = np.concatenate(([False], flags, [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return [(int(a), int(b) - 1) for a, b in zip(edges[::2], edges[1::2], strict=True)]


def _points(span: pd.Timedelta, interval: pd.Timedelta) -> int:
    return max(1, int(np.ceil(span / interval)))


def assess(series: pd.Series, interval: pd.Timedelta, rules: QualityRules | None = None) -> QualityReport:
    rules = rules or QualityRules()
    index = series.index
    assert isinstance(index, pd.DatetimeIndex)
    values = series.to_numpy(dtype=float)
    present = ~np.isnan(values)
    issues: list[QualityIssue] = []

    def add(kind: IssueKind, first: int, last: int, detail: str) -> None:
        issues.append(
            QualityIssue(
                kind=kind,
                start=index[first].to_pydatetime(),
                end=index[last].to_pydatetime(),
                n_points=last - first + 1,
                detail=detail,
            )
        )

    for first, last in _runs(~present):
        if last - first + 1 >= _points(rules.min_gap, interval):
            add("gap", first, last, f"{(last - first + 1) * interval} without readings")

    # runs of identical consecutive readings (NaN breaks a run)
    same_as_previous = np.zeros(len(values), dtype=bool)
    same_as_previous[1:] = present[1:] & present[:-1] & (values[1:] == values[:-1])
    for first, last in _runs(same_as_previous):
        first -= 1  # the run starts at the first of the equal readings
        n = last - first + 1
        value = values[first]
        if value == 0:
            if n >= _points(rules.min_zero_run, interval):
                add("zero_run", first, last, f"{n * interval} of zero readings")
        elif n >= _points(rules.min_stuck, interval):
            add("stuck", first, last, f"{n * interval} stuck at {value:g}")

    for first, last in _runs(present & (values < 0)):
        add("negative", first, last, f"min {np.nanmin(values[first : last + 1]):g}")

    positive = values[present & (values > 0)]
    if positive.size >= 100:
        ceiling = rules.spike_factor * float(np.percentile(positive, 99))
        for first, last in _runs(present & (values > ceiling)):
            peak = float(np.nanmax(values[first : last + 1]))
            add("spike", first, last, f"peak {peak:g}, {peak / ceiling * rules.spike_factor:.0f}x the 99th percentile")

    issues.sort(key=lambda i: i.start)
    return QualityReport(
        series=str(series.name),
        n_points=len(values),
        coverage=float(present.mean()) if len(values) else 0.0,
        issues=issues,
    )
