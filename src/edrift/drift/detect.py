"""Drift episodes against a baseline (port of v1's `analyserSerie` and `derives`).

z = (actual - reference) / reference / model error at the series' step. An episode is a maximal run of
consecutive periods on the same side of the reference with |z| >= 1, kept when it lasts at least 3 periods or
reaches |z| >= 3 once. A period whose reference is under 5 % of the series' median reference gets no z: it never
starts an episode, but extends one it touches when its gap has the same sign.

Before any of this, reading errors are set aside: a period whose gap exceeds 10 times the larger of its reference
and the series' median reading (a unit slip, a meter reset) is not a drift and is not compared. In v1 this rule
was patched into the analysis at build time by the forecast module; here it is a named step with its own output.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

SIGNAL = 2.0
"""|z| counted as out of the tunnel"""
CONTINUE = 1.0
STRONG = 3.0
MIN_LENGTH = 3
FLOOR = 0.05
READING_ERROR = 10.0
STILL_REPORTING = pd.Timedelta(days=35)

Direction = Literal["over", "under"]


@dataclass(frozen=True)
class Episode:
    series: str
    start: pd.Timestamp
    end: pd.Timestamp
    """start of the last period in the episode"""
    first: int
    last: int
    n_periods: int
    direction: Direction
    gap: float
    """actual - reference, summed over the episode"""
    reference: float
    z_max: float
    open: bool = False
    """touches the series' last compared period while the data are still current"""

    @property
    def share(self) -> float:
        return self.gap / self.reference


@dataclass
class SeriesDrift:
    series: str
    periods: pd.DatetimeIndex
    actual: np.ndarray
    reference: np.ndarray
    gap: np.ndarray
    relative: np.ndarray
    z: np.ndarray
    low_reference: np.ndarray
    floor: float
    error: float | None
    reason: str | None
    """why the series could not be analysed, if so"""
    reading_errors: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    """periods set aside as reading errors before the analysis"""
    episodes: list[Episode] = field(default_factory=list)
    last_compared: int = -1


def reading_errors(actual: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """|actual - reference| > 10 x max(|reference|, median positive reading)."""
    positive = np.sort(actual[~np.isnan(actual) & (actual > 0)])
    median = float(positive[len(positive) >> 1]) if positive.size else 0.0
    if median <= 0:
        return np.zeros(len(actual), dtype=bool)
    both = ~np.isnan(actual) & ~np.isnan(reference)
    flagged = np.zeros(len(actual), dtype=bool)
    flagged[both] = np.abs(actual[both] - reference[both]) > READING_ERROR * np.maximum(np.abs(reference[both]), median)
    return flagged


def analyse(
    series: str, periods: pd.DatetimeIndex, actual: np.ndarray, reference: np.ndarray, error: float | None
) -> SeriesDrift:
    """periods: one entry per period (already aggregated). NaN = no value."""
    actual = np.asarray(actual, dtype=float)
    reference = np.asarray(reference, dtype=float)
    errors = reading_errors(actual, reference)
    actual = np.where(errors, np.nan, actual)
    reference = np.where(errors, np.nan, reference)
    n = len(periods)
    gap = np.full(n, np.nan)
    relative = np.full(n, np.nan)
    z = np.full(n, np.nan)
    low = np.zeros(n, dtype=bool)
    comparable = ~np.isnan(actual) & ~np.isnan(reference) & (reference > 0)
    refs = np.sort(reference[comparable])
    floor = FLOOR * float(refs[len(refs) // 2]) if refs.size else 0.0
    has_error = error is not None and error > 0
    gap[comparable] = actual[comparable] - reference[comparable]
    relative[comparable] = gap[comparable] / reference[comparable]
    low[comparable] = reference[comparable] < floor
    if has_error:
        scored = comparable & ~low
        z[scored] = relative[scored] / error  # type: ignore[operator]
    reason = (
        None
        if has_error and comparable.any()
        else ("model error not available at this step" if not has_error else "no period with both actual and reference")
    )
    drift = SeriesDrift(series, periods, actual, reference, gap, relative, z, low, floor, error, reason, errors)
    compared = np.flatnonzero(comparable)
    drift.last_compared = int(compared[-1]) if compared.size else -1

    def side(k: int) -> int:
        return int(np.sign(z[k])) if not np.isnan(z[k]) and abs(z[k]) >= CONTINUE else 0

    def extends(k: int, sign: int) -> bool:
        return has_error and bool(low[k]) and int(np.sign(gap[k])) == sign

    i = free = 0
    while i < n:
        sign = side(i)
        if not sign:
            i += 1
            continue
        first, last = i, i
        while first - 1 >= free and extends(first - 1, sign):
            first -= 1
        while last + 1 < n and (side(last + 1) == sign or extends(last + 1, sign)):
            last += 1
        span = slice(first, last + 1)
        zs = np.abs(z[span])
        z_max = float(np.nanmax(zs)) if np.any(~np.isnan(zs)) else 0.0
        length = last - first + 1
        if length >= MIN_LENGTH or z_max >= STRONG:
            drift.episodes.append(
                Episode(
                    series=series,
                    start=periods[first],
                    end=periods[last],
                    first=first,
                    last=last,
                    n_periods=length,
                    direction="over" if sign > 0 else "under",
                    gap=float(gap[span].sum()),
                    reference=float(reference[span].sum()),
                    z_max=z_max,
                )
            )
        i = free = last + 1
    return drift


def mark_open(drifts: list[SeriesDrift]) -> list[Episode]:
    """Flag episodes still running at the end of the data, and return all episodes by decreasing |gap|."""
    ends = [d.periods[d.last_compared] for d in drifts if d.last_compared >= 0]
    if not ends:
        return []
    data_end = max(ends)
    for d in drifts:
        d.episodes = [
            Episode(
                **{
                    **e.__dict__,
                    "open": e.last == d.last_compared and d.periods[d.last_compared] >= data_end - STILL_REPORTING,
                }
            )
            for e in d.episodes
        ]
    return sorted((e for d in drifts for e in d.episodes), key=lambda e: -abs(e.gap))
