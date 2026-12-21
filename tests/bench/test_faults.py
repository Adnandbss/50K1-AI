from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from edrift.bench.faults import FaultSpec, SiteProfile, hour_of_week, inject, site_profile

TZ = "Europe/Oslo"
INDEX = pd.date_range("2019-01-07", periods=4 * 168, freq="h", tz="UTC")
LOCAL = INDEX.tz_convert(TZ)
SLOT = hour_of_week(INDEX, TZ)
OCCUPIED = np.zeros(168, dtype=bool)
for d in range(5):
    OCCUPIED[d * 24 + 8 : d * 24 + 16] = True  # Monday-Friday 08:00-15:59
TYPICAL = np.where(OCCUPIED, 100.0, 20.0)
PROFILE = SiteProfile(local_tz=TZ, typical=TYPICAL, occupied=OCCUPIED, heating_slope=2.0)
LOAD = pd.Series(TYPICAL[SLOT], index=INDEX)
TEMP = pd.Series(np.full(len(INDEX), 5.0), index=INDEX)
START = datetime.fromisoformat("2019-01-21T00:00:00+00:00")
AFTER = pd.Timestamp(START) <= INDEX


def delta(spec: FaultSpec) -> np.ndarray:
    return inject(LOAD, TEMP, spec, PROFILE).to_numpy() - LOAD.to_numpy()


def test_nothing_changes_before_the_start() -> None:
    for cause in ("night_baseload", "step_change", "weekend_operation"):
        d = delta(FaultSpec(cause=cause, start=START, params={"share": 0.5}))
        assert np.all(d[~AFTER] == 0)


def test_night_baseload_adds_a_constant_in_unoccupied_hours() -> None:
    d = delta(FaultSpec(cause="night_baseload", start=START, params={"share": 0.5}))
    unoccupied = ~OCCUPIED[SLOT]
    assert np.all(d[AFTER & unoccupied] == 10.0) and np.all(d[AFTER & ~unoccupied] == 0)


def test_schedule_shift_extends_the_occupied_day() -> None:
    d = delta(FaultSpec(cause="schedule_shift", subtype="earlier_start", start=START, params={"hours": 2}))
    hours = LOCAL.hour
    weekday = LOCAL.day_of_week < 5
    extended = AFTER & weekday & ((hours == 6) | (hours == 7))
    assert np.all(d[extended] == 80.0) and np.all(d[AFTER & ~extended] == 0)
    later = delta(FaultSpec(cause="schedule_shift", subtype="later_end", start=START, params={"hours": 1}))
    assert np.all(later[AFTER & weekday & (hours == 16)] == 80.0) and later.sum() == 80.0 * 5 * 2


def test_weekend_operation_brings_weekends_towards_weekdays() -> None:
    d = delta(FaultSpec(cause="weekend_operation", start=START, params={"share": 0.5}))
    weekend = LOCAL.day_of_week >= 5
    working_hours = (LOCAL.hour >= 8) & (LOCAL.hour < 16)
    assert np.all(d[AFTER & weekend & working_hours] == 40.0)
    assert np.all(d[~weekend] == 0) and np.all(d[AFTER & weekend & ~working_hours] == 0)


def test_heating_sensitivity_grows_with_cold_and_step_change_scales() -> None:
    d = delta(FaultSpec(cause="heating_sensitivity", start=START, params={"share": 0.5}))
    assert np.all(d[AFTER] == pytest.approx(0.5 * 2.0 * (15 - 5)))
    step = delta(FaultSpec(cause="step_change", start=START, params={"share": 0.1}))
    assert step[AFTER] == pytest.approx(0.1 * LOAD.to_numpy()[AFTER])


def test_meter_faults_replace_readings_within_their_window() -> None:
    end = datetime.fromisoformat("2019-01-23T00:00:00+00:00")
    window = AFTER & (pd.Timestamp(end) > INDEX)
    zero = inject(LOAD, TEMP, FaultSpec(cause="meter_fault", subtype="zero", start=START, end=end), PROFILE)
    assert np.all(zero[window] == 0) and zero[~window].equals(LOAD[~window])
    stuck = inject(LOAD, TEMP, FaultSpec(cause="meter_fault", subtype="stuck", start=START, end=end), PROFILE)
    assert (stuck[window] == stuck[window].iloc[0]).all() and stuck[window].iloc[0] == LOAD[~AFTER].iloc[-1]
    spike = delta(FaultSpec(cause="meter_fault", subtype="spike", start=START, end=end, params={"factor": 100}))
    assert np.count_nonzero(spike) == 1
    unit = inject(LOAD, TEMP, FaultSpec(cause="meter_fault", subtype="unit_error", start=START, end=end), PROFILE)
    assert unit[window].to_numpy() == pytest.approx(LOAD[window].to_numpy() * 1000)


def test_closure_brings_occupied_hours_down_to_sunday_level() -> None:
    end = datetime.fromisoformat("2019-01-26T00:00:00+00:00")
    closed = inject(LOAD, TEMP, FaultSpec(cause="non_routine_event", start=START, end=end), PROFILE)
    window = AFTER & (pd.Timestamp(end) > INDEX)
    assert np.all(closed[window] == 20.0) and closed[~window].equals(LOAD[~window])


def test_profile_is_learned_from_the_baseline() -> None:
    index = pd.date_range("2019-01-07", periods=8 * 168, freq="h", tz="UTC")
    base = pd.Series(TYPICAL[hour_of_week(index, TZ)], index=index)
    # a 5-day cold/mild cycle, so temperature is not tied to the day of the week
    temp = pd.Series(np.where((np.arange(len(index)) // 60) % 2 == 0, -5.0, 10.0), index=index)
    load = base + 3.0 * np.maximum(0, 15 - temp)
    profile = site_profile(load, temp, OCCUPIED, TZ)
    assert profile.heating_slope == pytest.approx(3.0, rel=0.05)
    assert profile.unoccupied_level > 0 and profile.typical.shape == (168,)
