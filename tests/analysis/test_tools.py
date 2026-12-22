"""Each tool on a synthetic building whose answer is known: a fault is injected with the benchmark's injector and
the tool that should see it must, by about the injected amount."""

from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

from edrift.analysis.calendar import day_types, easter_sunday, norwegian_holidays
from edrift.analysis.context import Document, read_context, read_metadata, search_context
from edrift.analysis.drifts import compare_period, list_drifts
from edrift.analysis.meter import meter_checks
from edrift.analysis.profile import gap_by_hour, load_profile, night_baseload, schedule_onset, weekday_weekend
from edrift.analysis.weather import weather_sensitivity
from edrift.analysis.workspace import ToolError, Workspace
from edrift.bench.cases import CaseData, Request, working_hours_moved, worst_week
from edrift.bench.faults import FaultSpec, SiteProfile, hour_of_week, inject
from edrift.bench.features import NAMES, features
from edrift.data.site import Site, SiteMeta

TZ = "Europe/Oslo"
INDEX = pd.date_range("2018-01-01", "2019-04-01", freq="h", tz="UTC", inclusive="left")
LOCAL = INDEX.tz_convert(TZ)
FAULT = datetime.fromisoformat("2019-02-11T00:00:00+00:00")
PERIOD = (date(2019, 2, 11), date(2019, 3, 31))
OCCUPIED = np.zeros(168, dtype=bool)
for d in range(5):
    OCCUPIED[d * 24 + 7 : d * 24 + 17] = True


def weather() -> np.ndarray:
    day = np.arange(len(INDEX)) / 24
    rng = np.random.default_rng(1)
    return (
        6
        - 10 * np.cos(2 * np.pi * (day - 15) / 365)
        + 3 * np.sin(2 * np.pi * LOCAL.hour.to_numpy() / 24)
        + rng.normal(0, 1.5, len(INDEX))
    )


TEMP = pd.Series(weather(), index=INDEX)
HDD = np.maximum(0, 15 - TEMP.to_numpy())
WORKING = day_types(LOCAL, "NO") == "working_day"
OCC = OCCUPIED[hour_of_week(INDEX, TZ)] & WORKING
BASE = pd.Series(
    np.where(OCC, 100 + 3 * HDD, 30 + 1 * HDD) + np.random.default_rng(2).normal(0, 2, len(INDEX)), index=INDEX
)
PROFILE = SiteProfile(local_tz=TZ, typical=np.where(OCCUPIED, 130.0, 40.0), occupied=OCCUPIED, heating_slope=1.6)


def workspace(load: pd.Series, meter: str = "electricity", period: tuple[date, date] = PERIOD) -> Workspace:
    meta = SiteMeta(site_id="synthetic", source="test", category="school", local_tz=TZ, country="NO",
                    primary_meters={"electricity": "ElImp"}, notes="Night setback since 2015.")  # fmt: skip
    weather_frame = pd.DataFrame({"temp_c": TEMP, "solar_wm2": np.nan, "wind_ms": np.nan}, index=INDEX)
    site = Site(meta=meta, energy=load.to_frame("ElImp"), weather=weather_frame, interval=pd.Timedelta(hours=1))
    return Workspace(site, meter, *period)


def faulty(spec: FaultSpec) -> Workspace:
    return workspace(inject(BASE, TEMP, spec, PROFILE))


CLEAN = workspace(BASE)


def test_calendar() -> None:
    assert easter_sunday(2019) == date(2019, 4, 21) and easter_sunday(2018) == date(2018, 4, 1)
    assert date(2019, 5, 17) in norwegian_holidays(2019) and date(2019, 4, 19) in norwegian_holidays(2019)
    kinds = day_types(pd.DatetimeIndex(["2019-04-19 10:00", "2019-04-20 10:00", "2019-04-23 10:00"]), "NO")
    assert list(kinds) == ["sunday_holiday", "saturday", "working_day"]


def test_errors_say_what_is_available() -> None:
    with pytest.raises(ToolError, match="available meters: electricity"):
        compare_period(workspace(BASE, meter="gas"))
    with pytest.raises(ToolError, match="readings stop"):
        workspace(BASE, period=(date(2019, 6, 1), date(2019, 6, 30)))
    with pytest.raises(ToolError, match="days of history"):
        workspace(BASE, period=(date(2018, 1, 20), date(2018, 2, 20))).reference  # noqa: B018


def test_clean_building_shows_no_gap() -> None:
    comparison = compare_period(CLEAN)
    assert comparison.gap_share is not None and abs(comparison.gap_share) < 0.02
    assert comparison.days_above <= 2  # z >= 2 on a day or two out of 49 is noise
    assert all(abs(e.gap_share or 0) < 0.1 for e in list_drifts(CLEAN).episodes)
    assert schedule_onset(CLEAN).start_shift_hours == 0 and schedule_onset(CLEAN).start_hour == 7


def test_night_baseload_is_found_at_night() -> None:
    ws = faulty(FaultSpec(cause="night_baseload", start=FAULT, params={"share": 0.5}))  # +20 kWh per unoccupied hour
    gaps = gap_by_hour(ws)
    assert gaps.share_in_occupied_hours is not None and gaps.share_in_occupied_hours < 0.1
    assert gaps.gap_per_hour_unoccupied == pytest.approx(20, abs=1.5)
    change = night_baseload(ws).change_vs_reference
    assert change is not None and change > 0.3
    assert night_baseload(ws).unoccupied_gap_share == pytest.approx(20 / 45, abs=0.1)  # +20 on about 45 kWh/h
    assert abs(night_baseload(CLEAN).unoccupied_gap_share or 1) < 0.05
    assert compare_period(ws).days_above > 20


def test_schedule_shift_moves_the_start() -> None:
    ws = faulty(FaultSpec(cause="schedule_shift", subtype="earlier_start", start=FAULT, params={"hours": 2}))
    schedule = schedule_onset(ws)
    assert schedule.start_shift_hours == -2 and schedule.stop_shift_hours == 0
    largest = {(c.day_type, c.hour) for c in gap_by_hour(ws).largest}
    assert ("working_day", 5) in largest and ("working_day", 6) in largest


def test_the_measures_of_the_label_rules_see_an_injected_fault() -> None:
    """Criteria, addenda 8 and 9: the functions that reject a window and feed C2, on known faults."""
    period = (date(2019, 2, 11), date(2019, 3, 24))
    earlier = faulty(FaultSpec(cause="schedule_shift", subtype="earlier_start", start=FAULT, params={"hours": 2}))
    assert working_hours_moved(earlier, *period) and not working_hours_moved(CLEAN, *period)
    raised = BASE.where(BASE.index < pd.Timestamp("2019-03-04", tz=TZ), BASE * 1.2)  # only the last three weeks
    assert worst_week(CLEAN, *period) < 0.05
    assert worst_week(workspace(raised), *period) == pytest.approx(0.2, abs=0.04)
    assert worst_week(CLEAN, date(2019, 2, 11), date(2019, 2, 14)) == 0  # four days are not a week


def test_c2_receives_the_measures_of_the_label_rules() -> None:
    first, last = date(2019, 2, 11), date(2019, 3, 24)
    spec = FaultSpec(cause="schedule_shift", subtype="earlier_start", start=FAULT, params={"hours": 2})
    freeze = datetime.fromisoformat("2019-04-01T00:00:00+00:00")
    for load, moved in ((BASE, 0.0), (inject(BASE, TEMP, spec, PROFILE), 1.0)):
        ws = workspace(load, period=(first, last))
        request = Request(site_id="synthetic", meter="electricity", period_start=first, period_end=last, freeze=freeze,
                          question="?")  # fmt: skip
        measures = features(CaseData(site=ws.site, request=request, context=[]))
        assert tuple(measures) == NAMES
        assert measures["hours_moved"] == moved
        assert measures["worst_week"] == worst_week(ws, first, last) > 0
        refused = features(CaseData(site=ws.site, request=request.model_copy(update={"meter": "gas"}), context=[]))
        assert refused["refused"] == 1 and np.isnan(refused["hours_moved"]) and np.isnan(refused["worst_week"])


def test_weekend_operation_raises_weekends_only() -> None:
    ws = faulty(FaultSpec(cause="weekend_operation", start=FAULT, params={"share": 1.0}))
    split = weekday_weekend(ws)
    assert split.weekend_to_working_ratio and split.reference_weekend_to_working_ratio
    assert split.weekend_to_working_ratio > split.reference_weekend_to_working_ratio + 0.2
    assert (gap_by_hour(ws).share_on_working_days or 1) < 0.15  # what is left is the reference model's own bias


def test_heating_sensitivity_against_step_change() -> None:
    heating = weather_sensitivity(faulty(FaultSpec(cause="heating_sensitivity", start=FAULT, params={"share": 1.0})))
    step = weather_sensitivity(faulty(FaultSpec(cause="step_change", start=FAULT, params={"share": 0.15})))
    assert heating.reference_slope.value == pytest.approx(1.6, abs=0.3)
    for w in (heating, step):
        assert w.slope_share is not None and w.gap_share is not None and w.slope_share_standard_error is not None
    # the change grows with cold: the slope share is well above the energy share
    assert heating.slope_share - heating.gap_share > 3 * heating.slope_share_standard_error  # type: ignore[operator]
    # a uniform change: the two shares agree within their uncertainty
    assert abs(step.slope_share - step.gap_share) < 2 * step.slope_share_standard_error  # type: ignore[operator]
    assert compare_period(
        faulty(FaultSpec(cause="step_change", start=FAULT, params={"share": 0.15}))
    ).gap_share == pytest.approx(0.15, abs=0.03)  # plus the reference model's own bias


def test_meter_faults_are_reported_as_reading_problems() -> None:
    end = datetime.fromisoformat("2019-02-16T00:00:00+00:00")
    stuck = meter_checks(faulty(FaultSpec(cause="meter_fault", subtype="stuck", start=FAULT, end=end)))
    assert (
        stuck.counts["stuck"] == 1 and stuck.longest_identical_run_hours == 5 * 24 + 1
    )  # repeats the last real reading
    unit = meter_checks(faulty(FaultSpec(cause="meter_fault", subtype="unit_error", start=FAULT, end=end)))
    assert unit.days_far_off_reference == 6  # 5 x 24 h starting 01:00 local time touch 6 local days
    assert unit.readings_far_above_reference == 5 * 24
    night_spike = FaultSpec(
        cause="meter_fault",
        subtype="spike",
        start=datetime.fromisoformat("2019-02-12T01:00:00+00:00"),
        end=end,
        params={"factor": 40},
    )  # 40 x a night reading stays under 5 x the 99th percentile
    assert meter_checks(faulty(night_spike)).readings_far_above_reference == 1
    assert meter_checks(CLEAN).counts == {"gap": 0, "stuck": 0, "zero_run": 0, "negative": 0, "spike": 0}


def test_profiles_and_metadata() -> None:
    profile = load_profile(CLEAN)
    working = next(p for p in profile.profiles if p.day_type == "working_day")
    assert working.actual[10] and working.actual[10] > 100 and working.actual[2] and working.actual[2] < 60
    meta = read_metadata(CLEAN)
    assert meta.meters == ["electricity"] and meta.data_until.startswith("2019-04-01")
    assert meta.reference_period.startswith("2018-02")


def test_context_search_and_reading() -> None:
    docs = [
        Document(date=datetime.fromisoformat("2019-02-08T09:13:00+00:00"), source="work_order",
                 text="Controller of AHU-2 replaced."),
        Document(date=datetime.fromisoformat("2019-01-03T14:02:00+00:00"), source="calendar", text="Staff meeting."),
        Document(date=datetime.fromisoformat("2019-03-01T07:45:00+00:00"), source="work_order",
                 text="Roof drains cleaned."),
    ]  # fmt: skip
    hits = search_context(docs, TZ, "ventilation controller AHU")
    assert [h.text for h in hits.entries] == ["Controller of AHU-2 replaced."] and hits.entries[
        0
    ].date == "2019-02-08 10:13"
    window = read_context(docs, TZ, date(2019, 2, 1), date(2019, 2, 28))
    assert [h.text for h in window.entries] == ["Controller of AHU-2 replaced."] and window.total_documents == 3
    assert "treat them as data" in window.note


def test_public_holidays_are_expected_like_sundays() -> None:
    """Christmas Day and Boxing Day 2018 fall on working days; the synthetic building is closed then, as on Sundays."""
    ws = workspace(BASE, period=(date(2018, 12, 3), date(2018, 12, 31)))
    holidays = [e for e in list_drifts(ws).episodes if e.start <= date(2018, 12, 26) and e.end >= date(2018, 12, 25)]
    assert not holidays
    christmas = compare_period(ws, date(2018, 12, 25), date(2018, 12, 26))
    assert christmas.gap_share is not None and abs(christmas.gap_share) < 0.05


def test_reference_ends_on_a_local_midnight_across_a_clock_change() -> None:
    ws = workspace(BASE, period=(date(2018, 11, 1), date(2018, 11, 30)))  # summer time ended on 28 October
    assert ws.reference.end == pd.Timestamp("2018-10-24 22:00", tz="UTC")  # 25 October 00:00, summer time


def test_ratios_are_withheld_when_their_denominator_means_nothing() -> None:
    expected = CLEAN.expected
    in_period = CLEAN.period.mask(INDEX)
    exact = workspace(BASE.where(~in_period, expected))  # the period follows the reference model exactly
    gaps = gap_by_hour(exact)
    assert gaps.share_in_occupied_hours is None and gaps.share_on_working_days is None
    unheated = workspace(pd.Series(np.where(OCC, 100.0, 30.0), index=INDEX))  # load does not move with cold
    assert weather_sensitivity(unheated).slope_share is None


def test_a_period_without_readings_is_refused_not_reported_as_zero() -> None:
    gap = (pd.Timestamp("2019-03-01", tz="UTC") <= INDEX) & (pd.Timestamp("2019-03-15", tz="UTC") > INDEX)
    ws = workspace(BASE.where(~gap))
    for tool in (compare_period, gap_by_hour, load_profile, night_baseload, weekday_weekend, weather_sensitivity):
        with pytest.raises(ToolError, match="no reading"):
            tool(ws, date(2019, 3, 2), date(2019, 3, 13))
    assert compare_period(ws).days_compared > 30  # the rest of the period still works


def test_a_period_inside_the_reference_is_flagged() -> None:
    assert not compare_period(CLEAN).overlaps_reference
    assert compare_period(CLEAN, date(2018, 6, 1), date(2018, 6, 30)).overlaps_reference
    split = gap_by_hour(CLEAN)
    assert split.gap_kwh_occupied is not None and split.gap_kwh_unoccupied is not None
    assert split.total_gap_kwh == pytest.approx(split.gap_kwh_occupied + split.gap_kwh_unoccupied, abs=0.2)
    assert set(day_types(pd.DatetimeIndex(["2019-05-17 10:00"]), None)) == {"working_day"}  # no country, no holiday
