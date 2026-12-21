import numpy as np
import pandas as pd
import pytest

from edrift.baseline.towt import fit_towt, hour_of_week, temperature_segments
from edrift.baseline.validate import fit_metrics

TZ = "Europe/Oslo"


def synthetic_building(weeks: int = 10, noise: float = 1.0) -> tuple[pd.Series, pd.Series, np.ndarray]:
    """Occupied Monday-Friday 07:00-17:59; heating below 15 °C, steeper when occupied."""
    rng = np.random.default_rng(3)
    index = pd.date_range("2019-01-07", periods=weeks * 168, freq="h", tz="UTC")
    local = index.tz_convert(TZ)
    how = hour_of_week(local)
    occupied = (local.day_of_week < 5) & (local.hour >= 7) & (local.hour < 18)
    temp = 5 + 8 * np.sin(2 * np.pi * np.arange(len(index)) / (24 * 21)) + 3 * np.sin(2 * np.pi * local.hour / 24)
    heating = np.maximum(0, 15 - temp)
    load = np.where(occupied, 120 + 4 * heating, 30 + 1.5 * heating) + rng.normal(0, noise, len(index))
    truth = np.zeros(168, dtype=bool)
    truth[np.unique(how[occupied])] = True
    return pd.Series(load, index=index), pd.Series(temp, index=index), truth


def test_temperature_segments_sum_back_to_temperature() -> None:
    t = np.array([-10.0, 0.0, 10.0, 15.0, 20.0, 30.0, 35.0])
    assert temperature_segments(t).sum(axis=1) == pytest.approx(t)


def test_towt_finds_the_schedule_and_fits_closely() -> None:
    load, temp, truth = synthetic_building()
    model = fit_towt(load, temp, TZ)
    assert (model.occupied == truth).mean() > 0.95
    predicted = model.predict(load.index.tz_convert(TZ), temp.to_numpy())  # type: ignore[union-attr]
    metrics = fit_metrics(load.to_numpy(), predicted, model.n_params, "hourly")
    assert metrics.cv_rmse < 0.03 and abs(metrics.nmbe) < 0.005 and metrics.passes


def test_towt_predicts_nan_without_temperature_and_refuses_short_data() -> None:
    load, temp, _ = synthetic_building()
    model = fit_towt(load, temp, TZ)
    temp_missing = temp.to_numpy().copy()
    temp_missing[:5] = np.nan
    predicted = model.predict(load.index.tz_convert(TZ), temp_missing)  # type: ignore[union-attr]
    assert np.isnan(predicted[:5]).all() and not np.isnan(predicted[5:]).any()
    with pytest.raises(ValueError, match="two weeks"):
        fit_towt(load.iloc[:200], temp.iloc[:200], TZ)


def test_fit_metrics_and_guideline_14_verdict() -> None:
    actual = np.full(100, 10.0) + np.linspace(-1, 1, 100)
    assert fit_metrics(actual, actual, 2, "hourly").cv_rmse == 0
    biased = fit_metrics(actual, actual * 0.8, 0, "hourly")
    assert biased.nmbe == pytest.approx(0.2)
    assert not biased.passes and "fails" in biased.verdict()
    assert fit_metrics(actual, actual * 0.97, 0, "monthly").passes
    with pytest.raises(ValueError):
        fit_metrics(np.zeros(5), np.zeros(5), 0, "hourly")
