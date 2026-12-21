from pathlib import Path

import pandas as pd
import pytest

from edrift.data.datasets import drammen, steel
from edrift.data.paths import data_dir
from edrift.data.site import check_index

DRAMMEN_SAMPLE = """\ufeffHeader_line;24
building_category;Sch
floor_area;1200
year_of_construction;1984
notes;Ventilation on all night because of radon.
time_zone;Etc/Gmt-1
building_id;9999

;Weather variable;Weather variable;Weather variable;Weather variable;Electricity import;Heat use
;C;W/m2;m/s;deg;Wh;Wh
;Temperature Outdoor;Global Solar;Wind speed;Wind dir;Electricity imported;Heat total
TimeStamp;Tout;SolGlob;WindSpd;WindDir;ElImp;HtTot
2018-01-01T00:00:00+0100;-1.5;0;1.2;100;12000;30000
2018-01-01T01:00:00+0100;-1.7;0;1.1;101;;31000
2018-01-01T03:00:00+0100;-2.0;0;1.0;102;11000;32000
2018-01-01T03:00:00+0100;-2.0;0;1.0;102;99999;32000
"""

STEEL_SAMPLE = """\ufeffdate,Usage_kWh,Lagging_Current_Reactive.Power_kVarh,NSM,WeekStatus,Day_of_week,Load_Type
01/01/2018 23:30,3.0,1,84600,Weekday,Monday,Light_Load
01/01/2018 23:45,4.0,1,85500,Weekday,Monday,Light_Load
01/01/2018 00:00,5.0,1,0,Weekday,Monday,Light_Load
02/01/2018 00:15,6.0,1,900,Weekday,Tuesday,Light_Load
"""


@pytest.fixture
def raw_root(tmp_path: Path) -> Path:
    (tmp_path / "drammen").mkdir()
    (tmp_path / "drammen" / "building_9999.txt").write_text(DRAMMEN_SAMPLE, encoding="utf-8")
    (tmp_path / "acier").mkdir()
    (tmp_path / "acier" / "Steel_industry_data.csv").write_text(STEEL_SAMPLE, encoding="utf-8")
    return tmp_path


def test_drammen_parses_units_time_and_metadata(raw_root: Path) -> None:
    site = drammen.load("9999", root=raw_root)
    assert drammen.building_ids(raw_root) == ["9999"]
    assert site.meta.category == "school"
    assert site.meta.floor_area_m2 == 1200
    assert site.meta.notes == "Ventilation on all night because of radon."
    assert site.meta.primary_meters == {"electricity": "ElImp", "heat": "HtTot"}
    # 00:00+01:00 is 23:00 UTC the day before; the missing 02:00 hour is reinstated as NaN
    assert site.energy.index[0] == pd.Timestamp("2017-12-31 23:00", tz="UTC")
    assert len(site.energy) == 4
    elec = site.meter("electricity")
    assert elec.iloc[0] == pytest.approx(12.0)  # Wh -> kWh
    assert pd.isna(elec.iloc[1]) and pd.isna(elec.iloc[2])
    assert elec.iloc[3] == pytest.approx(11.0)  # first of the duplicated rows is kept
    assert site.weather["temp_c"].iloc[0] == pytest.approx(-1.5)
    assert pd.isna(site.weather["temp_c"].iloc[2])
    assert site.local_index()[0].hour == 0


def test_steel_moves_midnight_rows_to_the_next_day(raw_root: Path) -> None:
    site = steel.load(root=raw_root)
    local = site.local_index()
    usage = site.meter("electricity")
    # interval starts, local time: 23:15, 23:30, 23:45 on 1 January, then 00:00 on 2 January
    assert [(t.day, t.hour, t.minute) for t in local] == [(1, 23, 15), (1, 23, 30), (1, 23, 45), (2, 0, 0)]
    assert usage.tolist() == [3.0, 4.0, 5.0, 6.0]
    assert site.weather["temp_c"].isna().all()


@pytest.mark.parametrize(
    ("index", "message"),
    [
        (pd.date_range("2018-01-01", periods=3, freq="h"), "UTC"),
        (pd.DatetimeIndex(["2018-01-01 01:00", "2018-01-01 00:00"], tz="UTC"), "sorted"),
        (pd.DatetimeIndex(["2018-01-01 00:00", "2018-01-01 00:00"], tz="UTC"), "duplicate"),
        (pd.DatetimeIndex(["2018-01-01 00:00", "2018-01-01 02:00"], tz="UTC"), "regular"),
    ],
)
def test_check_index_rejects_bad_indexes(index: pd.DatetimeIndex, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        check_index(index, pd.Timedelta(hours=1))


requires_raw = pytest.mark.skipif(
    not (data_dir() / "drammen").is_dir(), reason="raw datasets not available (set EDRIFT_DATA_DIR)"
)


@requires_raw
def test_real_drammen_and_steel_load() -> None:
    ids = drammen.building_ids()
    assert len(ids) == 45
    sites = [drammen.load(i) for i in ids]
    assert sum("heat" in s.meta.primary_meters for s in sites) == 6
    assert all(s.energy.index[0].year in (2017, 2018) for s in sites)
    plant = steel.load()
    assert len(plant.energy) == 35040
    assert plant.meter("electricity").notna().all()


@requires_raw
def test_weekly_keeps_clock_change_weeks_in_local_time() -> None:
    from edrift.data.aggregate import weekly

    site = drammen.load("6396")
    local, fixed = weekly(site), weekly(site, tz="Etc/GMT-1")
    assert len(local) == len(fixed)
    spring, autumn = pd.Timestamp("2018-03-19"), pd.Timestamp("2018-10-22")  # 167 h and 169 h weeks in Oslo
    hourly = site.meter("electricity").tz_convert("Europe/Oslo").tz_localize(None)
    for week in (spring, autumn):
        readings = hourly[(hourly.index >= week) & (hourly.index < week + pd.Timedelta(days=7))]
        assert local.loc[week, "ElImp"] == pytest.approx(readings.mean() * len(readings))


@requires_raw
def test_tools_work_on_the_steel_plant() -> None:
    """15-minute data, no weather, a Korean site: no temperature terms and no Norwegian holidays."""
    from datetime import date

    from edrift.analysis.drifts import compare_period
    from edrift.analysis.profile import load_profile
    from edrift.analysis.workspace import Workspace

    ws = Workspace(steel.load(), "electricity", date(2018, 10, 1), date(2018, 10, 31))
    assert ws.model.knots is None and ws.model.interval == pd.Timedelta(minutes=15)
    comparison = compare_period(ws)
    assert comparison.days_compared >= 28 and abs(comparison.gap_share or 1) < 0.5
    may_17 = ws.day_type[(ws.local.month == 5) & (ws.local.day == 17)]
    assert set(may_17) == {"working_day"}  # a Thursday, and not a holiday in Korea
    assert {p.day_type for p in load_profile(ws).profiles} >= {"working_day", "saturday"}
