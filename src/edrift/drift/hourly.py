"""Drift detection on hourly data: a TOWT reference fitted on a baseline period, compared day by day.

Hourly residuals are too noisy to read one by one, so actual and reference are summed per local day, and the
episode rules of `detect.analyse` run on days. The daily error used for z is the robust relative error of the
model on its own baseline days: 1.4826 x median |actual - reference| / reference, the same estimator as the weekly
baseline, without its degrees-of-freedom factor (a TOWT has about 180 parameters for 365 days, and the factor would
be dominated by the time-of-week terms that daily sums average out).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from edrift.baseline.model import ROBUST
from edrift.baseline.towt import TowtModel, fit_towt
from edrift.drift.detect import SeriesDrift, analyse

MIN_DAY_COVERAGE = 0.9


@dataclass(frozen=True)
class DailyComparison:
    days: pd.DatetimeIndex
    """local calendar days (naive dates)"""
    actual: np.ndarray
    reference: np.ndarray
    """NaN on days with less than 90 % of intervals compared"""


@dataclass(frozen=True)
class HourlyDrift:
    model: TowtModel
    reference: pd.Series
    """hourly reference over the whole series"""
    daily: DailyComparison
    daily_error: float
    drift: SeriesDrift


def daily_sums(actual: pd.Series, reference: pd.Series, local_tz: str) -> DailyComparison:
    """Sum both series per local day, over intervals where both are known; days under 90 % coverage are NaN."""
    index = actual.index
    assert isinstance(index, pd.DatetimeIndex)
    both = actual.notna() & reference.notna()
    day = index.tz_convert(local_tz).tz_localize(None).normalize()
    frame = pd.DataFrame(
        {"a": actual.where(both).to_numpy(), "r": reference.where(both).to_numpy(), "n": both.to_numpy(), "all": 1},
        index=day,
    )
    grouped = frame.groupby(level=0).sum(min_count=1)
    enough = (grouped["n"] >= MIN_DAY_COVERAGE * grouped["all"]).to_numpy()
    scale = (grouped["all"] / grouped["n"].where(grouped["n"] > 0)).to_numpy()  # complete days with missing hours
    return DailyComparison(
        days=pd.DatetimeIndex(grouped.index),
        actual=np.where(enough, grouped["a"].to_numpy() * scale, np.nan),
        reference=np.where(enough, grouped["r"].to_numpy() * scale, np.nan),
    )


def robust_daily_error(daily: DailyComparison) -> float | None:
    known = ~np.isnan(daily.actual) & ~np.isnan(daily.reference) & (daily.reference > 0)
    if known.sum() < 30:
        return None
    rel = np.abs(daily.actual[known] - daily.reference[known]) / daily.reference[known]
    return float(ROBUST * np.median(rel))


def hourly_drift(
    series: str,
    load: pd.Series,
    temp: pd.Series | None,
    local_tz: str,
    baseline: tuple[pd.Timestamp, pd.Timestamp],
    until: pd.Timestamp | None = None,
) -> HourlyDrift:
    """Fit TOWT on [baseline start, baseline end), then look for daily drift episodes from the baseline end to `until`.

    Data after `until` are ignored (the data freeze of an investigation).
    """
    index = load.index
    assert isinstance(index, pd.DatetimeIndex)
    if until is not None:
        keep = index < until
        load, temp, index = load[keep], (temp[keep] if temp is not None else None), index[keep]
    fit_rows = (index >= baseline[0]) & (index < baseline[1])
    model = fit_towt(load[fit_rows], local_tz, temp[fit_rows] if temp is not None else None)
    reference = pd.Series(model.predict(index, temp.to_numpy() if temp is not None else None), index=index)
    error = robust_daily_error(daily_sums(load[fit_rows], reference[fit_rows], local_tz))
    after = index >= baseline[1]
    daily = daily_sums(load[after], reference[after], local_tz)
    drift = analyse(series, daily.days, daily.actual, daily.reference, error)
    return HourlyDrift(model=model, reference=reference, daily=daily, daily_error=error or float("nan"), drift=drift)
