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
    assert any("no unit" in w for w in report.warnings)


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


def test_wh_and_kwh_by_header_and_by_magnitude(tmp_path: Path) -> None:
    elec, heat, other = (truth("2023-01-02", 24 * 7, seed=seed) for seed in (0, 1, 2))
    rows = [["Timestamp", "Electricity (Wh)", "District heating [kWh]", "Unlabelled"]]
    rows += [
        [f"{t:%Y-%m-%d %H:%M}", f"{1000 * e:.0f}", f"{h:.3f}", f"{1000 * 1000 * o:.0f}"]
        for t, e, h, o in zip(local(elec.index), elec, heat, other, strict=True)
    ]
    site, report = ingest(write_csv(tmp_path / "units.csv", rows, ","), PARIS)

    assert site.meta.primary_meters == {
        "electricity": "Electricity (Wh)",
        "heat": "District heating [kWh]",
        "Unlabelled": "Unlabelled",
    }
    assert_series(site.meter("electricity"), elec)
    assert_series(site.meter("heat"), heat)
    np.testing.assert_allclose(site.meter("Unlabelled").to_numpy(), 1000 * other.to_numpy())  # Wh read as kWh x 1000
    assert report.columns[3].unit == "Wh (from magnitude)"
    assert any("too much for kWh" in w for w in report.warnings)


def test_offsets_and_newest_first(tmp_path: Path) -> None:
    load = truth("2023-06-05", 24 * 7)
    aware = pd.DatetimeIndex(load.index).tz_convert(PARIS)
    rows = [[t.isoformat(), f"{v:.3f}"] for t, v in zip(aware, load, strict=True)]
    site, report = ingest(write_csv(tmp_path / "iso.csv", [["start", "kWh"], *rows[::-1]], ","), PARIS)

    assert_series(site.meter("electricity"), load)
    assert any("newest first" in a for a in report.assumptions)
    assert any("UTC offset" in a for a in report.assumptions)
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
