"""Messy synthetic exports, written to tmp_path, must give back the known truth they were made from."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import pytest

from edrift.data.ingest import ingest

PARIS = "Europe/Paris"


def truth(start: str, periods: int, freq: str = "h", tz: str = PARIS, seed: int = 0) -> pd.Series:
    """A load with a daily cycle, kWh per interval, rounded as a file would write it; indexed by UTC starts."""
    index = pd.date_range(pd.Timestamp(start, tz=tz), periods=periods, freq=freq).tz_convert("UTC")
    hours = np.asarray((index - index[0]) / pd.Timedelta(hours=1))
    rng = np.random.default_rng(seed)
    values = 40 + 25 * np.sin(2 * np.pi * hours / 24) + rng.normal(0, 3, periods)
    return pd.Series(np.round(np.abs(values), 3), index=index)


def outdoor(index: pd.DatetimeIndex) -> pd.Series:
    hours = np.arange(len(index))
    return pd.Series(np.round(4 + 6 * np.sin(2 * np.pi * (hours - 9) / 24), 1), index=index)


def local(index: pd.Index, tz: str = PARIS) -> pd.DatetimeIndex:
    assert isinstance(index, pd.DatetimeIndex)
    return index.tz_convert(tz).tz_localize(None)


def write_csv(path: Path, rows: list[list[str]], sep: str, encoding: str = "utf-8") -> Path:
    path.write_bytes("\n".join(sep.join(r) for r in rows).encode(encoding))
    return path


def comma(x: float, digits: int = 3) -> str:
    """European number: thousands dot, decimal comma."""
    return f"{x:,.{digits}f}".replace(",", " ").replace(".", ",").replace(" ", ".")


def assert_series(actual: pd.Series, expected: pd.Series) -> None:
    pd.testing.assert_series_equal(actual, expected, check_names=False, check_freq=False, check_index_type=False)


def test_semicolon_decimal_comma_latin1(tmp_path: Path) -> None:
    load = truth("2023-01-02", 24 * 21) * 40  # above 1000: thousands separators appear
    temp = outdoor(pd.DatetimeIndex(load.index))
    rows = [["Horodatage", "Énergie active (kWh)", "Température extérieure (°C)"]]
    rows += [
        [f"{t:%d/%m/%Y %H:%M}", comma(v), comma(c, 1)] for t, v, c in zip(local(load.index), load, temp, strict=True)
    ]
    site, report = ingest(write_csv(tmp_path / "export.csv", rows, ";", "latin-1"), PARIS, "FR")

    assert (report.separator, report.decimal, report.encoding) == ("semicolon", ",", "cp1252")
    assert site.interval == pd.Timedelta(hours=1)
    assert site.meta.primary_meters == {"electricity": "Énergie active (kWh)"}
    assert_series(site.meter("electricity"), load)
    assert_series(site.weather["temp_c"], temp)
    assert report.stamps_mark == "start"  # whole days, 00:00 to 23:00
    assert report.intervals_missing == 0


def test_excel_with_title_block_and_unit_row(tmp_path: Path) -> None:
    load = truth("2023-02-06", 24 * 14)
    book = openpyxl.Workbook()
    sheet = book.active
    assert sheet is not None
    sheet.append(["Consumption report - Building 7"])
    sheet.append(["Exported by the metering portal"])
    sheet.append([])
    sheet.append(["Timestamp", "Main meter", "Tout"])
    sheet.append([None, "kWh", "°C"])
    temp = outdoor(pd.DatetimeIndex(load.index))
    for t, v, c in zip(local(load.index), load, temp, strict=True):
        sheet.append([t.to_pydatetime(), float(v), float(c)])
    path = tmp_path / "building7.xlsx"
    book.save(path)

    site, report = ingest(path, PARIS)

    assert report.file_format == "excel"
    assert [c.role for c in report.columns] == ["timestamp", "energy", "temperature"]
    assert report.columns[1].unit == "kWh"
    assert_series(site.meter("electricity"), load)
    assert_series(site.weather["temp_c"], temp)


def test_excel_serial_dates(tmp_path: Path) -> None:
    load = truth("2023-03-06", 4 * 24 * 7, freq="15min")
    serials = (local(load.index) - pd.Timestamp("1899-12-30")) / pd.Timedelta(days=1)
    book = openpyxl.Workbook()
    sheet = book.active
    assert sheet is not None
    sheet.append(["Date", "Energy kWh"])
    for s, v in zip(serials, load, strict=True):
        sheet.append([float(s), float(v)])
    path = tmp_path / "serials.xlsx"
    book.save(path)

    site, report = ingest(path, PARIS)

    assert "Excel serial" in report.timestamp
    assert site.interval == pd.Timedelta(minutes=15)
    assert_series(site.meter("electricity"), load)
    assert site.weather["temp_c"].isna().all()


def test_separate_date_and_time_columns_with_24h_end_stamps(tmp_path: Path) -> None:
    load = truth("2023-01-09", 24 * 7)
    rows = [["Date", "Heure", "Conso (kWh)"]]
    for t, v in zip(local(load.index), load, strict=True):
        end = t + pd.Timedelta(hours=1)
        day, clock = (t.strftime("%d/%m/%Y"), "24:00") if end.hour == 0 else (end.strftime("%d/%m/%Y"), f"{end:%H:%M}")
        rows.append([day, clock, f"{v:.3f}"])
    site, report = ingest(write_csv(tmp_path / "daytime.csv", rows, ","), PARIS)

    assert report.stamps_mark == "end"
    assert [c.role for c in report.columns[:2]] == ["timestamp", "timestamp"]
    assert_series(site.meter("electricity"), load)


def test_tab_utf16_month_first_dates_and_time_ranges(tmp_path: Path) -> None:
    load = truth("2023-01-02", 2 * 24 * 10, freq="30min")  # days 2-11: each date also reads as day-first
    rows = [["Day", "Period", "Consumption"]]
    for t, v in zip(local(load.index), load, strict=True):
        rows.append([f"{t:%m/%d/%Y}", f"{t:%H:%M}-{t + pd.Timedelta(minutes=30):%H:%M}", f"{v:.3f}"])
    site, report = ingest(write_csv(tmp_path / "export.txt", rows, "\t", "utf-16"), PARIS)

    assert (report.separator, report.encoding) == ("tab", "utf-16")
    assert_series(site.meter("electricity"), load)
    assert any("ranges" in a for a in report.assumptions)
    assert any("Wh or kWh" in a for a in report.assumptions)


def test_jittered_start_and_end_columns(tmp_path: Path) -> None:
    load = truth("2023-01-02", 24 * 7)
    rows = [["From", "To", "Energy kWh", "Indoor temp C"]]
    for t, v in zip(local(load.index), load, strict=True):
        rows.append([f"{t + pd.Timedelta(seconds=3)}", f"{t + pd.Timedelta(hours=1)}", f"{v:.3f}", "21.0"])
    site, report = ingest(write_csv(tmp_path / "pairs.csv", rows, ","), PARIS)

    assert_series(site.meter("electricity"), load)  # on the hour again, not 3 s past it
    assert report.columns[3].role == "ignored"  # an indoor temperature is not weather
    assert site.weather["temp_c"].isna().all()
    assert any("snapped" in w for w in report.warnings)


def test_cumulative_counter_with_a_reset(tmp_path: Path) -> None:
    load = truth("2023-01-02", 24 * 10)
    reset = 100  # the meter is swapped: the reading at this instant starts again from zero
    readings = np.concatenate(([0.0], np.cumsum(load.to_numpy())))[:-1] + 52_000.0
    readings[reset:] = np.concatenate(([0.0], np.cumsum(load.to_numpy()[reset:])))[:-1]
    rows = [["Time", "Index (kWh)"]]
    rows += [[f"{t:%Y-%m-%d %H:%M}", f"{r:.3f}"] for t, r in zip(local(load.index), readings, strict=True)]
    site, report = ingest(write_csv(tmp_path / "counter.csv", rows, ","), PARIS)

    energy = site.meter("electricity")
    assert report.columns[1].kind == "counter"
    assert np.isnan(energy.iloc[reset - 1]) and np.isnan(energy.iloc[-1])  # the reset, and after the last reading
    expected = load.copy()
    expected.iloc[[reset - 1, -1]] = np.nan
    np.testing.assert_allclose(energy.to_numpy(), expected.to_numpy(), atol=1e-6)
    assert any("fell 1 time" in w for w in report.warnings)


def test_power_column_in_kw(tmp_path: Path) -> None:
    load = truth("2023-01-02", 4 * 24 * 7, freq="15min")
    rows = [["Date/heure", "Puissance moyenne (kW)"]]
    rows += [[f"{t:%Y-%m-%d %H:%M}", f"{4 * v:.3f}"] for t, v in zip(local(load.index), load, strict=True)]
    site, report = ingest(write_csv(tmp_path / "power.csv", rows, ","), PARIS)

    assert report.columns[1].kind == "power"
    np.testing.assert_allclose(site.meter("electricity").to_numpy(), load.to_numpy(), atol=1e-9)


def test_missing_duplicate_and_conflicting_rows(tmp_path: Path) -> None:
    load = truth("2023-01-02", 24 * 14)
    stamps = local(load.index)
    rows = [[f"{t:%Y-%m-%d %H:%M}", f"{v:.3f}"] for t, v in zip(stamps, load, strict=True)]
    missing = [30, 31, 32, 33, 34, 35, 200]
    copies = [rows[50], rows[51]]
    conflict = [rows[80][0], "999.000"]
    kept = [r for i, r in enumerate(rows) if i not in missing]
    body = kept[:60] + copies + kept[60:85] + [conflict] + kept[85:] + [["Total", "12345"]]
    site, report = ingest(write_csv(tmp_path / "gaps.csv", [["Timestamp", "kWh"], *body], ","), PARIS)

    expected = load.copy()
    expected.iloc[missing] = np.nan
    assert_series(site.meter("electricity"), expected)
    assert (report.intervals_missing, report.rows_duplicate, report.rows_conflicting) == (7, 2, 1)
    assert report.rows_unparseable == 1  # the totals line


def test_clock_changes_in_local_time(tmp_path: Path) -> None:
    load = truth("2023-03-20", 24 * 7 * 33)  # spans the spring and autumn changes of 2023
    rows = [["Date", "Electricity kWh"]]
    rows += [[f"{t:%Y-%m-%d %H:%M:%S}", f"{v:.3f}"] for t, v in zip(local(load.index), load, strict=True)]
    assert sum(r[0] == "2023-10-29 02:00:00" for r in rows) == 2
    assert not any(r[0] == "2023-03-26 02:00:00" for r in rows)
    site, report = ingest(write_csv(tmp_path / "dst.csv", rows, ","), PARIS)

    assert_series(site.meter("electricity"), load)
    assert report.intervals_missing == 0 and report.rows_duplicate == 0
    assert any("summer time" in a for a in report.assumptions)


def test_standard_time_all_year(tmp_path: Path) -> None:
    load = truth("2023-03-20", 24 * 14, tz="UTC")
    stamps = pd.DatetimeIndex(load.index).tz_localize(None) + pd.Timedelta(hours=1)  # UTC+1 all year
    rows = [["Timestamp", "kWh"]] + [[f"{t:%Y-%m-%d %H:%M}", f"{v:.3f}"] for t, v in zip(stamps, load, strict=True)]
    site, report = ingest(write_csv(tmp_path / "fixed.csv", rows, ","), PARIS)

    assert_series(site.meter("electricity"), load)
    assert any("standard time all year" in a for a in report.assumptions)


def test_wh_and_kwh_by_header(tmp_path: Path) -> None:
    elec, heat, other = (truth("2023-01-02", 24 * 7, seed=seed) for seed in (0, 1, 2))
    rows = [["Timestamp", "Electricity (Wh)", "District heating [kWh]", "Unlabelled"]]
    rows += [
        [f"{t:%Y-%m-%d %H:%M}", f"{1000 * e:.0f}", f"{h:.3f}", f"{o:.3f}"]
        for t, e, h, o in zip(local(elec.index), elec, heat, other, strict=True)
    ]
    site, report = ingest(write_csv(tmp_path / "units.csv", rows, ","), PARIS)

    assert site.meta.primary_meters == {"electricity": "Electricity (Wh)", "heat": "District heating [kWh]"}
    assert_series(site.meter("electricity"), elec)
    assert_series(site.meter("heat"), heat)
    assert report.columns[3].role == "ignored"  # unlabelled next to labelled columns: not energy


def unlabelled_file(tmp_path: Path, values: pd.Series, name: str) -> Path:
    rows = [["Date", "Consumption"]] + [
        [f"{t:%Y-%m-%d %H:%M}", f"{v:.0f}"] for t, v in zip(local(values.index), values, strict=True)
    ]
    return write_csv(tmp_path / name, rows, ";")


def test_unlabelled_small_building_in_wh_is_an_open_question(tmp_path: Path) -> None:
    wh = (truth("2024-01-08", 24 * 7) * 250).round()  # about 10 kWh an hour, written in Wh
    site, report = ingest(unlabelled_file(tmp_path, wh, "small.csv"), PARIS)

    assert_series(site.meter("electricity"), wh)  # kWh is the guess: values exactly as written
    [doubt] = [a for a in report.assumptions if "Wh or kWh" in a]
    assert "kWh assumed" in doubt and "1000x too large" in doubt
    assert report.columns[1].unit == "kWh (assumed)"


def test_unlabelled_large_numbers_are_read_as_wh_and_said(tmp_path: Path) -> None:
    wh = (truth("2024-01-08", 24 * 7) * 1000).round()  # 15-70 MWh an hour if it were kWh
    site, report = ingest(unlabelled_file(tmp_path, wh, "large.csv"), PARIS)

    assert_series(site.meter("electricity"), wh / 1000)
    assert any("Wh assumed" in a and "1000x too small" in a for a in report.assumptions)


def test_helper_columns_are_never_the_meter(tmp_path: Path) -> None:
    load = (truth("2024-01-08", 4 * 24 * 7, freq="15min") / 4).round(3)
    rows = [["Horodatage", "Pas", "Consommation (kWh)"]]
    rows += [
        [f"{t:%d/%m/%Y %H:%M}", str(i % 96 + 1), f"{v:.3f}".replace(".", ",")]
        for i, (t, v) in enumerate(zip(local(load.index), load, strict=True))
    ]
    site, report = ingest(write_csv(tmp_path / "pas.csv", rows, ";"), PARIS)

    assert site.meta.primary_meters == {"electricity": "Consommation (kWh)"}
    assert list(site.energy.columns) == ["Consommation (kWh)"]
    assert_series(site.meter("electricity"), load)
    assert report.columns[1].role == "ignored"
    assert any("read as a decimal mark" in a for a in report.assumptions)  # '6,050' could be 6050: said

    hourly = truth("2024-01-08", 24 * 14)
    rows = [["Date", "Weekday", "Hour", "Energy (kWh)"]]
    rows += [
        [f"{t:%Y-%m-%d %H:%M}", str(t.isoweekday()), str(t.hour), f"{v:.3f}"]
        for t, v in zip(local(hourly.index), hourly, strict=True)
    ]
    site, report = ingest(write_csv(tmp_path / "weekday.csv", rows, ";"), PARIS)
    assert site.meta.primary_meters == {"electricity": "Energy (kWh)"}
    assert [c.role for c in report.columns] == ["timestamp", "ignored", "ignored", "energy"]
    assert_series(site.meter("electricity"), hourly)


def test_helper_column_found_by_its_values(tmp_path: Path) -> None:
    load = truth("2024-01-08", 24 * 14)
    rows = [["Date", "A", "B"]]
    rows += [[f"{t:%Y-%m-%d %H:%M}", str(t.hour), f"{v:.3f}"] for t, v in zip(local(load.index), load, strict=True)]
    site, report = ingest(write_csv(tmp_path / "ab.csv", rows, ";"), PARIS)

    assert site.meta.primary_meters == {"electricity": "B"}
    assert "hour of day" in report.columns[1].reason
    assert_series(site.meter("electricity"), load)


def test_excel_numbers_stored_as_text_with_a_decimal_comma(tmp_path: Path) -> None:
    load = truth("2024-01-08", 24 * 14).round(1)
    book = openpyxl.Workbook()
    sheet = book.active
    assert sheet is not None
    sheet.append(["Dato", "Forbruk (kWh)"])
    for t, v in zip(local(load.index), load, strict=True):
        sheet.append([t.to_pydatetime(), f"{v:.1f}".replace(".", ",")])
    path = tmp_path / "tekst.xlsx"
    book.save(path)

    site, report = ingest(path, PARIS)

    assert report.decimal == ","
    assert_series(site.meter("electricity"), load)


def test_thousands_comma_next_to_plain_integers(tmp_path: Path) -> None:
    load = (truth("2024-01-08", 24 * 21) * 30).round()  # 400-2000 kWh: some written 1,336, some 892
    rows = [["Date", "Energy (kWh)"]] + [
        [f"{t:%Y-%m-%d %H:%M}", f"{v:,.0f}"] for t, v in zip(local(load.index), load, strict=True)
    ]
    assert any("," in r[1] for r in rows[1:]) and any("," not in r[1] for r in rows[1:])
    site, report = ingest(write_csv(tmp_path / "thousands.csv", rows, ";"), PARIS)

    assert_series(site.meter("electricity"), load)
    assert any("thousands separator" in a for a in report.assumptions)


def test_naive_utc_and_standard_time_exports_state_the_zone(tmp_path: Path) -> None:
    load = truth("2024-02-05", 24 * 7, tz="UTC")
    rows = [["Timestamp", "Energy (kWh)"]]
    rows += [[f"{t:%Y-%m-%d %H:%M}", f"{v:.3f}"] for t, v in zip(local(load.index, "UTC"), load, strict=True)]
    site, report = ingest(write_csv(tmp_path / "utc.csv", rows, ";"), PARIS)

    # read as Paris winter time, a UTC export lands 1 h early: exactly what the report warns about
    assert_series(site.meter("electricity"), load.set_axis(pd.DatetimeIndex(load.index) - pd.Timedelta(hours=1)))
    assert any(f"local time in {PARIS}" in a and "UTC export would be shifted by 1 h" in a for a in report.assumptions)

    summer = truth("2024-05-06", 24 * 7, tz="Etc/GMT-1")  # a logger kept on UTC+1 all year
    rows = [["Time", "Energy (kWh)"]]
    stamps = local(summer.index, "Etc/GMT-1")
    rows += [[f"{t:%Y-%m-%d %H:%M}", f"{v:.3f}"] for t, v in zip(stamps, summer, strict=True)]
    site, report = ingest(write_csv(tmp_path / "standard.csv", rows, ";"), PARIS)

    assert_series(site.meter("electricity"), summer.set_axis(pd.DatetimeIndex(summer.index) - pd.Timedelta(hours=1)))
    assert any("UTC+2 h" in a and "standard time by 1 h" in a for a in report.assumptions)


def test_unlabelled_positive_temperature_is_not_energy(tmp_path: Path) -> None:
    load = truth("2024-06-03", 24 * 14)
    index = pd.DatetimeIndex(load.index)
    temp = pd.Series(np.round(19 + 7 * np.sin(2 * np.pi * (np.arange(len(index)) - 9) / 24), 1), index=index)
    rows = [["Date", "Energy (kWh)", "Ext"]]
    rows += [[f"{t:%Y-%m-%d %H:%M}", f"{v:.3f}", f"{c:.1f}"] for t, v, c in zip(local(index), load, temp, strict=True)]
    site, report = ingest(write_csv(tmp_path / "ext.csv", rows, ";"), PARIS)

    assert list(site.energy.columns) == ["Energy (kWh)"]
    assert report.columns[2].role == "temperature"
    assert_series(site.weather["temp_c"], temp)
    assert any("from its values alone" in w for w in report.warnings)


def test_counter_with_end_stamps_across_the_autumn_change(tmp_path: Path) -> None:
    load = truth("2023-10-23", 24 * 14)  # covers 29 October 2023
    ends = local(load.index + pd.Timedelta(hours=1))
    readings = 7000 + np.cumsum(load.to_numpy())  # the total at the end of each interval
    rows = [["End of interval", "Meter index (kWh)"]]
    rows += [[f"{t:%Y-%m-%d %H:%M}", f"{r:.3f}"] for t, r in zip(ends, readings, strict=True)]
    assert sum(r[0] == "2023-10-29 02:00" for r in rows) == 2
    site, report = ingest(write_csv(tmp_path / "counter_end.csv", rows, ";"), PARIS)

    assert report.stamps_mark == "end" and report.columns[1].kind == "counter"
    expected = load.copy()
    expected.iloc[0] = np.nan  # no reading before the first interval ends
    np.testing.assert_allclose(site.meter("electricity").to_numpy(), expected.to_numpy(), atol=1e-6)
    assert site.energy.index[0] == load.index[0]
    assert any("clock changes match" in n for n in report.notes)


def test_day_month_tie_is_reported(tmp_path: Path) -> None:
    load = truth("2024-06-05", 24)  # one day: 05/06/2024 reads as 5 June or 6 May
    rows = [["Date", "Energy (kWh)"]] + [
        [f"{t:%d/%m/%Y %H:%M}", f"{v:.3f}"] for t, v in zip(local(load.index), load, strict=True)
    ]
    site, report = ingest(write_csv(tmp_path / "tie.csv", rows, ";"), PARIS)

    assert_series(site.meter("electricity"), load)
    assert any("day-first" in a and "month-first fits" in a for a in report.assumptions)


def test_offsets_and_newest_first(tmp_path: Path) -> None:
    load = truth("2023-06-05", 24 * 7)
    aware = pd.DatetimeIndex(load.index).tz_convert(PARIS)
    rows = [[t.isoformat(), f"{v:.3f}"] for t, v in zip(aware, load, strict=True)]
    site, report = ingest(write_csv(tmp_path / "iso.csv", [["start", "kWh"], *rows[::-1]], ","), PARIS)

    assert_series(site.meter("electricity"), load)
    assert any("newest first" in n for n in report.notes)
    assert any("UTC offset" in n for n in report.notes)
    assert "Timestamps" in report.text()


def test_unusable_files_say_why(tmp_path: Path) -> None:
    no_time = write_csv(tmp_path / "a.csv", [["Building", "kWh"]] + [["B1", f"{i}.5"] for i in range(20)], ",")
    with pytest.raises(ValueError, match="no timestamp column"):
        ingest(no_time, PARIS)

    odd = pd.date_range("2023-01-02", periods=50, freq="11min")
    odd_step = write_csv(tmp_path / "b.csv", [["Time", "kWh"]] + [[f"{t}", "1.5"] for t in odd], ",")
    with pytest.raises(ValueError, match="does not divide a week"):
        ingest(odd_step, PARIS)

    hours = pd.date_range("2023-01-02", periods=50, freq="h")
    no_energy = write_csv(tmp_path / "c.csv", [["Time", "Status"]] + [[f"{t}", "ok"] for t in hours], ",")
    with pytest.raises(ValueError, match="no numeric energy column"):
        ingest(no_energy, PARIS)

    with pytest.raises(ValueError, match="unknown time zone"):
        ingest(no_energy, "Paris")


def test_a_named_temperature_beats_a_smooth_unlabelled_column(tmp_path: Path) -> None:
    load = truth("2024-01-08", 24 * 21)
    index = pd.DatetimeIndex(load.index)
    submeter = pd.Series(np.round(8 + 4 * np.sin(2 * np.pi * np.arange(len(index)) / 24), 2), index=index)
    temp = outdoor(index) - 10
    rows = [["Date", "Submeter 2", "Energy (kWh)", "Outdoor temperature (°C)"]]
    rows += [
        [f"{t:%Y-%m-%d %H:%M}", f"{m:.2f}", f"{v:.3f}", f"{c:.1f}"]
        for t, m, v, c in zip(local(index), submeter, load, temp, strict=True)
    ]
    site, report = ingest(write_csv(tmp_path / "named.csv", rows, ";"), PARIS)

    assert_series(site.weather["temp_c"], temp)
    assert [c.role for c in report.columns] == ["timestamp", "ignored", "energy", "temperature"]
    assert_series(site.meter("electricity"), load)
    assert any("'Submeter 2' has no unit" in w for w in report.warnings)


def test_decimal_comma_with_exact_zeros_stays_decimal(tmp_path: Path) -> None:
    load = truth("2024-01-08", 24 * 21) + 30  # 30-100 kWh, three decimals; nights exactly 0
    night = pd.DatetimeIndex(local(load.index)).hour < 5
    load[night] = 0.0
    rows = [["Date", "Energi (kWh)"]]
    for t, v in zip(local(load.index), load, strict=True):
        rows.append([f"{t:%d.%m.%Y %H:%M}", "0" if v == 0 else f"{v:.3f}".replace(".", ",")])
    site, report = ingest(write_csv(tmp_path / "zeros.csv", rows, ";"), PARIS)

    assert_series(site.meter("electricity"), load)
    assert any("read as a decimal mark" in a and "1000x too small" in a for a in report.assumptions)


def test_a_flat_column_is_not_a_calendar_field_and_is_reported(tmp_path: Path) -> None:
    load = truth("2024-01-08", 24 * 21)  # January only: the month is 1 on every row
    rows = [["Date", "Site A", "Site B"]]
    rows += [[f"{t:%Y-%m-%d %H:%M}", f"{v:.3f}", "1"] for t, v in zip(local(load.index), load, strict=True)]
    site, report = ingest(write_csv(tmp_path / "flat.csv", rows, ";"), PARIS)

    assert_series(site.meter("electricity"), load)
    assert "month" not in report.columns[2].reason
    assert any("'Site B' takes only the values 1" in w for w in report.warnings)


def test_a_plain_file_reports_only_open_questions(tmp_path: Path) -> None:
    load = truth("2024-01-08", 24 * 21)
    load.iloc[::7] = np.round(load.iloc[::7] / 100, 3)  # some values below 1 settle the comma: 0,123
    rows = [["Date", "Consommation (kWh)"]]
    rows += [
        [f"{t:%Y-%m-%d %H:%M}", f"{v:.3f}".replace(".", ",")] for t, v in zip(local(load.index), load, strict=True)
    ]
    site, report = ingest(write_csv(tmp_path / "plain.csv", rows, ";"), PARIS)
    assert_series(site.meter("electricity"), load)
    assert len(report.assumptions) == 2  # the time zone and the start-of-interval reading, nothing else
    assert any("filed as electricity" in n for n in report.notes)

    points = write_csv(tmp_path / "points.csv", [[r[0], r[1].replace(",", ".")] for r in rows], ",")
    site, report = ingest(points, PARIS)
    assert_series(site.meter("electricity"), load)
    assert not any("three digits" in a for a in report.assumptions)  # a comma-separated file: '.' is decimal
