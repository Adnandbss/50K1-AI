import numpy as np
import pandas as pd
import pytest

from edrift.baseline.towt import KNOTS_C, fit_towt, interval_of_week, temperature_segments, trim_knots
from edrift.baseline.validate import G14_REGRESSION, LBNL_OPTION_C, fit_metrics

TZ = "Europe/Oslo"


def synthetic_building(weeks: int = 10, noise: float = 1.0, freq: str = "h") -> tuple[pd.Series, pd.Series, np.ndarray]:
    """Occupied Monday-Friday 07:00-17:59 local time; heating below 15 °C, steeper when occupied."""
    rng = np.random.default_rng(3)
    index = pd.date_range("2019-01-07", periods=weeks * 7 * 24 * (4 if freq == "15min" else 1), freq=freq, tz="UTC")
    local = index.tz_convert(TZ)
    occupied = (local.day_of_week < 5) & (local.hour >= 7) & (local.hour < 18)
    steps = np.arange(len(index))
    temp = 5 + 8 * np.sin(2 * np.pi * steps / len(index) * 3) + 3 * np.sin(2 * np.pi * local.hour.to_numpy() / 24)
    heating = np.maximum(0, 15 - temp)
    load = np.where(occupied, 120 + 4 * heating, 30 + 1.5 * heating) + rng.normal(0, noise, len(index))
    interval = pd.Timedelta(freq if freq != "h" else "1h")
    truth = np.zeros(7 * 24 * 60 // int(interval / pd.Timedelta(minutes=1)), dtype=bool)
    truth[np.unique(interval_of_week(local, interval)[occupied])] = True
    return pd.Series(load, index=index), pd.Series(temp, index=index), truth


def test_temperature_segments_sum_back_and_knots_are_trimmed() -> None:
    t = np.array([-10.0, 0.0, 10.0, 15.0, 20.0, 30.0, 35.0])
    assert temperature_segments(t, KNOTS_C).sum(axis=1) == pytest.approx(t)
    mild = np.linspace(0, 20, 1000)  # nothing above 26.7 °C: the two upper knots go
    assert trim_knots(mild, KNOTS_C) == KNOTS_C[:3]


def test_towt_finds_the_schedule_and_fits_closely() -> None:
    load, temp, truth = synthetic_building()
    model = fit_towt(load, TZ, temp)
    assert (model.occupied == truth).mean() > 0.95
    predicted = model.predict(pd.DatetimeIndex(load.index), temp.to_numpy())
    metrics = fit_metrics(load.to_numpy(), predicted, model.n_params)
    assert metrics.cv_rmse < 0.03 and metrics.r2 > 0.99


def test_towt_works_at_15_minutes_and_without_temperature() -> None:
    load, temp, _ = synthetic_building(weeks=4, freq="15min")
    with_temp = fit_towt(load, TZ, temp)
    assert len(with_temp.occupied) == 672
    without = fit_towt(load, TZ)
    assert without.knots is None and len(without.modes) == 1 and len(without.modes[0].level) == 672
    predicted = without.predict(pd.DatetimeIndex(load.index))
    assert not np.isnan(predicted).any()


def test_unseen_interval_of_week_gives_no_prediction() -> None:
    load, temp, _ = synthetic_building()
    local = pd.DatetimeIndex(load.index).tz_convert(TZ)
    tuesday_2am = (local.day_of_week == 1) & (local.hour == 2)
    model = fit_towt(load.where(~tuesday_2am), TZ, temp)
    predicted = model.predict(pd.DatetimeIndex(load.index), temp.to_numpy())
    assert np.isnan(predicted[tuesday_2am]).all() and not np.isnan(predicted[~tuesday_2am]).any()


def test_towt_predicts_nan_without_temperature_and_refuses_short_data() -> None:
    load, temp, _ = synthetic_building()
    model = fit_towt(load, TZ, temp)
    missing = temp.to_numpy().copy()
    missing[:5] = np.nan
    predicted = model.predict(pd.DatetimeIndex(load.index), missing)
    assert np.isnan(predicted[:5]).all() and not np.isnan(predicted[5:]).any()
    with pytest.raises(ValueError, match="needs temperature"):
        model.predict(pd.DatetimeIndex(load.index))
    with pytest.raises(ValueError, match="two weeks"):
        fit_towt(load.iloc[:200], TZ, temp.iloc[:200])


def test_fit_metrics_against_named_criteria() -> None:
    actual = np.full(100, 10.0) + np.linspace(-1, 1, 100)
    exact = fit_metrics(actual, actual, 2)
    assert exact.cv_rmse == 0 and exact.meets(G14_REGRESSION["under 12 months"])
    biased = fit_metrics(actual, actual * 0.8, 0)
    assert biased.nmbe == pytest.approx(0.2)
    assert not biased.meets(LBNL_OPTION_C) and "fails" in biased.verdict(LBNL_OPTION_C)
    assert "Guideline 14-2002" in exact.verdict(G14_REGRESSION["under 12 months"])
    with pytest.raises(ValueError, match="not positive"):
        fit_metrics(-actual, -actual, 0)


def test_towt_refuses_mismatched_or_irregular_steps_and_missing_temperature() -> None:
    load, temp, _ = synthetic_building()
    model = fit_towt(load, TZ, temp)
    quarter = pd.date_range(load.index[0], periods=100, freq="15min", tz="UTC")
    with pytest.raises(ValueError, match="regular"):
        model.predict(quarter, np.full(100, 5.0))
    with pytest.raises(ValueError, match="regular"):
        fit_towt(load.drop(load.index[1]), TZ, temp.drop(temp.index[1]))
    with pytest.raises(ValueError, match="temperature is entirely missing"):
        fit_towt(load, TZ, temp * np.nan)
