import numpy as np
import pandas as pd

from edrift.data.quality import QualityRules, assess

HOUR = pd.Timedelta(hours=1)


def hourly(values: list[float] | np.ndarray, name: str = "m") -> pd.Series:
    index = pd.date_range("2019-01-07", periods=len(values), freq="h", tz="UTC")
    return pd.Series(np.asarray(values, dtype=float), index=index, name=name)


def daily_cycle(days: int) -> np.ndarray:
    rng = np.random.default_rng(0)
    hours = np.arange(days * 24)
    return 50 + 30 * np.sin(2 * np.pi * (hours % 24) / 24) + rng.normal(0, 2, hours.size)


def test_clean_series_has_no_issues() -> None:
    report = assess(hourly(daily_cycle(30)), HOUR)
    assert report.issues == []
    assert report.coverage == 1.0


def test_gap_is_reported_with_its_span() -> None:
    values = daily_cycle(10)
    values[30:35] = np.nan
    report = assess(hourly(values), HOUR)
    [gap] = report.issues
    assert gap.kind == "gap" and gap.n_points == 5
    assert gap.start == hourly(values).index[30]
    assert report.coverage == 1 - 5 / values.size


def test_stuck_needs_a_full_day_and_zero_runs_are_separate() -> None:
    values = daily_cycle(20)
    values[100:111] = 42.0  # 11 h flat: a quiet night, not a fault
    values[200:230] = 42.0  # 30 h flat: stuck
    values[300:310] = 0.0  # 10 h of zeros
    report = assess(hourly(values), HOUR)
    assert report.count("stuck") == 1
    stuck = next(i for i in report.issues if i.kind == "stuck")
    assert stuck.n_points == 30 and "42" in stuck.detail
    assert report.count("zero_run") == 1


def test_negative_and_spike() -> None:
    values = daily_cycle(20)
    values[50] = -3.0
    values[400] = 5000.0
    report = assess(hourly(values), HOUR)
    assert report.count("negative") == 1
    assert report.count("spike") == 1
    mask = report.mask(hourly(values).index)
    assert mask.sum() == 2 and mask.iloc[400]


def test_thresholds_are_in_time_not_points() -> None:
    index = pd.date_range("2019-01-07", periods=4 * 24 * 3, freq="15min", tz="UTC")
    values = daily_cycle(3).repeat(4)
    values[10:14] = np.nan  # 1 h at 15-minute resolution
    report = assess(pd.Series(values, index=index), pd.Timedelta(minutes=15), QualityRules())
    assert report.count("gap") == 1
