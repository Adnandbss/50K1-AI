import numpy as np
import pandas as pd
import pytest

from edrift.drift.detect import analyse, mark_open, reading_errors

PERIODS = pd.date_range("2020-01-06", periods=30, freq="7D")


def flat(value: float = 100.0) -> np.ndarray:
    return np.full(len(PERIODS), value)


def test_sustained_overconsumption_is_one_episode() -> None:
    actual = flat()
    actual[10:15] = 130.0
    drift = analyse("m", PERIODS, actual, flat(), error=0.05)
    [episode] = drift.episodes
    assert (episode.first, episode.last, episode.n_periods, episode.direction) == (10, 14, 5, "over")
    assert episode.gap == 150.0 and episode.share == pytest.approx(0.3) and episode.z_max == pytest.approx(6.0)


def test_short_mild_runs_are_ignored_but_a_strong_single_period_counts() -> None:
    actual = flat()
    actual[3:5] = 107.0  # z = 1.4 for two periods: noise
    actual[20] = 80.0  # z = -4: a strong one-off saving
    drift = analyse("m", PERIODS, actual, flat(), error=0.05)
    [episode] = drift.episodes
    assert (episode.first, episode.n_periods, episode.direction) == (20, 1, "under")


def test_low_reference_extends_but_never_starts_an_episode() -> None:
    reference = flat()
    reference[[8, 9]] = 2.0  # under 5 % of the median reference: no z
    actual = reference.copy()
    actual[[8, 9]] = 4.0
    actual[10:12] = 130.0
    drift = analyse("m", PERIODS, actual, reference, error=0.05)
    assert np.isnan(drift.z[8]) and drift.low_reference[8]
    [episode] = drift.episodes
    assert (episode.first, episode.last) == (8, 11)


def test_reading_errors_are_set_aside_before_the_analysis() -> None:
    actual = flat()
    actual[5] = 100_000.0  # a unit slip
    assert reading_errors(actual, flat()).tolist() == [i == 5 for i in range(len(PERIODS))]
    drift = analyse("m", PERIODS, actual, flat(), error=0.05)
    assert drift.reading_errors[5] and np.isnan(drift.z[5]) and drift.episodes == []


def test_no_error_means_no_analysis() -> None:
    drift = analyse("m", PERIODS, flat(), flat(), error=None)
    assert drift.reason is not None and np.isnan(drift.z).all()


def test_open_episodes_touch_the_end_of_the_data() -> None:
    late = flat()
    late[-4:] = 140.0
    early = flat()
    early[2:6] = 60.0
    drifts = [analyse("late", PERIODS, late, flat(), 0.05), analyse("early", PERIODS, early, flat(), 0.05)]
    episodes = mark_open(drifts)
    assert [(e.series, e.open) for e in episodes] == [("late", True), ("early", False)]
