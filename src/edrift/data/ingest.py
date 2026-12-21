"""Turn an unknown meter export (CSV or Excel) into a validated `Site`, and say what had to be guessed.

A customer file comes with no mapping: the reader finds the table, the timestamps, the energy columns and an outdoor
temperature by itself, and every guess goes into an `IngestReport` in plain English so a person can check it.
The rule above all others: never return a plausible but wrong `Site` without a word. Whatever the file leaves open
(time zone, decimal mark, Wh or kWh, day or month first) is settled by the most likely reading *and* stated as an
assumption, with what a wrong guess would cost. Rows dropped, intervals left empty and counter resets are counted.

Decisions, in reading order:

- **Table.** CSV is decoded as UTF-8 (UTF-16 with a BOM), else Windows-1252, else Latin-1. The separator is the
  first of tab, semicolon and comma that splits the last 200 lines into a constant number of fields; the comma
  comes last because it is also a decimal mark. For Excel (`python-calamine`), the sheet with the most numbers and
  dates is read. Title blocks are skipped: data starts at the first run of five rows made mostly of numbers and
  dates, and the header is the fullest text row among the (at most three) rows just above, which also give unit
  hints such as a `kWh` line under the names.
- **Decimal mark,** decided on text numbers in rows that have a timestamp (Excel cells stored as text included).
  `12,5`, `0,125` or `1234,567` can only be decimals, and in a comma-separated file `.` is. `1,336` alone cannot
  be told from one thousand three hundred and thirty-six: if the same column also holds integers of 10 to 999 (a
  `0` proves nothing), or `1,234,567`, the comma groups thousands; otherwise it is read as decimal. Either way the
  report says which, and what the other reading would mean.
- **Timestamps.** In order: one column of date-times (ISO first, then day-first or month-first, whichever parses
  more cells and gives the more regular spacing; a tie is read day-first and reported); a column of Excel serial
  dates (numbers 20000-80000 spaced by whole minutes); a date column plus a time column (`HH:MM`, Excel times, or
  ranges such as `00:00-00:15`). `24:00` is midnight of the next day. Rows whose timestamp does not parse
  (footers, totals) are dropped.
- **Time zone.** Stamps with an offset are converted directly. Naive stamps are local time in `local_tz`, and the
  report always says so: confirmed when the file follows the zone's clock changes, otherwise with the shift a UTC
  export or a standard-time logger would suffer. At the autumn change the first of two equal stamps is summer
  time; a file that has stamps in the spring gap and never repeats an hour is read as standard time all year.
- **Start or end.** `Site` indexes interval starts. Stamps are read as ends when the evidence says so: `24:00`
  stamps, a header saying end/to/fin/bis, a file that runs from 00:15 to 00:00 instead of 00:00 to 23:45, or a
  second date-time column one step later. Otherwise they are assumed to be starts, and the report says so.
- **Time step.** The median spacing of distinct stamps; it must be hourly or finer and divide a week (the
  baseline fits one coefficient per interval of the week). Stamps off the grid by less than half a step are
  snapped to it. Exact duplicate rows are dropped; for a stamp repeated with different values the first row is
  kept. The index is then made regular, so missing intervals become NaN.
- **Columns,** each given the first role whose rule applies, in this order: not numeric (under 80 % numbers) ->
  ignored; temperature word in the header -> temperature; reactive energy, voltage, current, price, percentage...
  -> ignored; energy unit or word (kWh, conso, Verbrauch, forbruk...) -> energy; a time field in the header (step,
  hour, weekday...) or values equal to the hour, weekday or interval of each row (a field that varies in the
  file) -> ignored as a helper; values shaped like air temperature (in -40..45, smooth) -> temperature when no
  header names one and another column is labelled energy or some values are negative; any other unlabelled
  column -> ignored when another column is labelled energy, else energy if mostly non-negative and varied, with
  the doubt reported. A named temperature always beats one guessed from values.
- **Energy units** come from the header (Wh, kWh, MWh, kW, MW, W). Without one, Wh or kWh is an open question:
  kWh unless an hour would hold more than 20,000 of them, and the report says what the other reading would mean.
  Power (kW) is the average over the interval, so kWh = kW x step in hours. A column that almost never decreases
  is a cumulative counter: it becomes differences between consecutive readings, and a drop (a reset or a meter
  swap) leaves that interval missing, since its consumption is unknown.
- **Temperature.** At least 95 % of values in -40..45 °C (°F converted); others are set missing. Indoor, supply
  and return temperatures are not weather. With no temperature, weather is all NaN; the baselines fit without it.
- **Meters.** Each energy column is filed under its energy type from the header (electricity, heat, gas,
  cooling). Columns with a unit come before those with only a word, and the first untyped one is assumed to be
  electricity, which the report says (as a note when it is the only meter and its header names energy).

The report keeps three lists: assumptions (readings the file leaves open, where a wrong one changes values),
warnings (data problems and guesses from values alone) and notes (readings the file settles).
"""

from __future__ import annotations

import codecs
import csv
import math
import re
import warnings
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from edrift.data.site import Site, SiteMeta

WEEK = pd.Timedelta(days=7)
HOUR = pd.Timedelta(hours=1)
EXCEL_EPOCH = pd.Timestamp("1899-12-30")
SEPARATORS = {"\t": "tab", ";": "semicolon", ",": "comma"}  # in order of preference
TEMP_RANGE = (-40.0, 45.0)
WH_PER_HOUR_ABOVE = 20_000.0  # an unlabelled column above this many units per hour is taken as Wh

Role = Literal["timestamp", "energy", "temperature", "ignored"]
Kind = Literal["interval", "power", "counter"]


class ColumnReport(BaseModel):
    column: str = Field(description="header in the file")
    role: Role
    name: str | None = Field(default=None, description="column in the Site: an energy meter, or temp_c")
    unit: str | None = Field(default=None, description="unit as read in the file, before conversion to kWh or °C")
    kind: Kind | None = Field(default=None, description="energy columns: per interval, average power or counter")
    reason: str


class IngestReport(BaseModel):
    source: str
    file_format: Literal["csv", "excel"]
    encoding: str | None = None
    separator: str | None = None
    decimal: str | None = None
    sheet: str | None = None
    header_row: int | None = Field(description="1-based row of the header in the table read; None if none")
    timestamp: str = Field(description="how timestamps were read")
    stamps_mark: Literal["start", "end"]
    interval_minutes: float
    start: datetime = Field(description="first interval start, UTC")
    end: datetime = Field(description="last interval start, UTC")
    rows_read: int
    rows_unparseable: int = Field(description="rows dropped: no usable timestamp")
    rows_duplicate: int = Field(description="rows dropped: exact copies of another row")
    rows_conflicting: int = Field(description="rows dropped: same interval as an earlier row, other values")
    intervals_missing: int = Field(description="intervals with no row in the file, filled with NaN")
    columns: list[ColumnReport]
    assumptions: list[str] = Field(description="readings the file leaves open; a wrong one changes values")
    warnings: list[str] = Field(description="problems in the data, or guesses made from values alone")
    notes: list[str] = Field(default_factory=list, description="readings the file settles; for the record")

    def text(self) -> str:
        """The report as plain English, for a person checking the result."""
        lines = [
            f"{self.source}: {self.rows_read} rows read, {self.interval_minutes:g}-minute intervals "
            f"from {self.start:%Y-%m-%d %H:%M} to {self.end:%Y-%m-%d %H:%M} UTC.",
            f"Timestamps: {self.timestamp}; they mark interval {self.stamps_mark}s.",
            f"Dropped {self.rows_unparseable} rows without a timestamp, {self.rows_duplicate} duplicates and "
            f"{self.rows_conflicting} conflicting rows; {self.intervals_missing} missing intervals left empty.",
        ]
        lines += [f"- {c.column!r}: {c.role}{f' -> {c.name}' if c.name else ''}. {c.reason}" for c in self.columns]
        lines += [f"Assumed: {a}" for a in self.assumptions]
        lines += [f"Warning: {w}" for w in self.warnings]
        lines += [f"Note: {n}" for n in self.notes]
        return "\n".join(lines)


@dataclass
class _Log:
    assumptions: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


@dataclass
class _Raw:
    cells: pd.DataFrame
    file_format: Literal["csv", "excel"]
    encoding: str | None = None
    separator: str | None = None
    sheet: str | None = None


@dataclass
class _Stamps:
    values: pd.Series
    columns: list[str]
    how: str
    ends_evidence: str | None = None
    starts_evidence: str | None = None
    notes: list[str] = field(default_factory=list)


@dataclass
class _Unit:
    label: str
    to_kwh: float
    power: bool


# --- cells --------------------------------------------------------------------------------------------------------

_VALUE_TEXT = re.compile(r"[\d\s.,:/\-+TZ]*\d[\d\s.,:/\-+TZ]*")
_SPACES = re.compile(r"[\s\u00a0\u202f']")


def _is_empty(cell: object) -> bool:
    if cell is None or cell is pd.NaT:
        return True
    if isinstance(cell, float):
        return math.isnan(cell)
    return isinstance(cell, str) and not cell.strip()


def _is_number(cell: object) -> bool:
    return isinstance(cell, int | float | np.integer | np.floating) and not isinstance(cell, bool)


def _is_value(cell: object) -> bool:
    """A number or a date, as opposed to text such as a header or a title."""
    if _is_empty(cell) or isinstance(cell, bool):
        return False
    if _is_number(cell) or isinstance(cell, date | time | timedelta):
        return True
    return isinstance(cell, str) and _VALUE_TEXT.fullmatch(cell.strip()) is not None


def _is_data_row(row: tuple[object, ...]) -> bool:
    filled = [c for c in row if not _is_empty(c)]
    values = sum(_is_value(c) for c in filled)
    return len(filled) >= 2 and values >= max(1, math.ceil(len(filled) / 2))


def _to_number(column: pd.Series, decimal: str) -> pd.Series:
    def one(cell: object) -> float:
        if _is_number(cell):
            return float(cell)  # type: ignore[arg-type]
        if not isinstance(cell, str):
            return math.nan
        text = _SPACES.sub("", cell)
        text = text.replace(".", "").replace(",", ".") if decimal == "," else text.replace(",", "")
        try:
            return float(text)
        except ValueError:
            return math.nan

    return column.map(one).astype(float)


def _filled(column: pd.Series) -> int:
    return int(column.map(lambda c: not _is_empty(c)).sum())


# --- reading ------------------------------------------------------------------------------------------------------


def _read(path: Path) -> _Raw:
    if not path.exists():
        raise ValueError(f"{path}: no such file")
    if path.suffix.lower() in {".xlsx", ".xlsm", ".xls", ".xlsb", ".ods"}:
        return _read_excel(path)
    return _read_csv(path)


def _decode(data: bytes) -> tuple[str, str]:
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return data.decode("utf-16"), "utf-16"
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(encoding), "utf-8" if encoding == "utf-8-sig" else encoding
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1"), "latin-1"


def _separator(lines: list[str]) -> str:
    tail = lines[-200:]
    for sep in SEPARATORS:
        counts = [len(row) - 1 for row in csv.reader(tail, delimiter=sep)]
        mode = max(set(counts), key=counts.count)
        if mode >= 1 and counts.count(mode) >= 0.9 * len(counts):
            return sep
    raise ValueError("cannot split the file into columns: no tab, semicolon or comma separates the rows evenly")


def _read_csv(path: Path) -> _Raw:
    text, encoding = _decode(path.read_bytes())
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError(f"{path.name}: the file is empty")
    sep = _separator(lines)
    rows = list(csv.reader(lines, delimiter=sep))
    width = max(len(r) for r in rows)
    cells = pd.DataFrame([r + [""] * (width - len(r)) for r in rows], dtype=object)
    return _Raw(cells=cells, file_format="csv", encoding=encoding, separator=SEPARATORS[sep])


def _read_excel(path: Path) -> _Raw:
    sheets = pd.read_excel(path, sheet_name=None, header=None, engine="calamine")
    if not sheets:
        raise ValueError(f"{path.name}: the workbook has no sheet")

    def values(frame: pd.DataFrame) -> int:
        return int(frame.map(_is_value).to_numpy().sum())

    name, cells = max(sheets.items(), key=lambda item: values(item[1]))
    return _Raw(cells=cells.astype(object), file_format="excel", sheet=str(name))


def _split_header(cells: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str], int | None]:
    """The data rows with named columns, each column's header text (lowercase, unit rows included), header row."""
    is_data = [_is_data_row(tuple(row)) for row in cells.itertuples(index=False)]
    first = next((i for i in range(len(is_data)) if all(is_data[i : i + 5])), None)
    if first is None:
        raise ValueError("no table found: no run of rows made mostly of numbers and dates")
    block: list[int] = []
    for i in range(first - 1, max(first - 4, -1), -1):
        if is_data[i] or all(_is_empty(c) for c in cells.iloc[i]):
            break
        block.append(i)
    header = max(block, key=lambda i: (_filled(cells.iloc[i]), -i)) if block else None

    names: list[str] = []
    hints: dict[str, str] = {}
    grid = cells.to_numpy()
    for j in range(grid.shape[1]):
        texts = [str(grid[i, j]).strip() for i in sorted(block) if not _is_empty(grid[i, j])]
        own = grid[header, j] if header is not None else None
        name = str(own).strip() if own is not None and not _is_empty(own) else (texts[0] if texts else "")
        name = name or f"column {j + 1}"
        while name in names:
            name += "'"
        names.append(name)
        hints[name] = " ".join(texts).lower()

    table = cells.iloc[first:].copy()
    table.columns = pd.Index(names)
    table = table[[n for n in names if _filled(table[n]) > 0]]
    table = table[[not all(_is_empty(c) for c in row) for row in table.itertuples(index=False)]]
    return table.reset_index(drop=True), hints, None if header is None else header + 1


def _count(text: pd.Series, pattern: str) -> int:
    return int(text.str.fullmatch(pattern).sum())


def _thousands_evidence(text: pd.Series, mark: str) -> bool:
    """In one column: `1,336` next to plain integers of 10 to 999, or `1,234,567`: the mark groups thousands.

    Integers below 10 prove nothing: a decimal-comma meter writes an exact zero as `0` as readily as `0,000`.
    An ungrouped integer of 1000 or more (a footer total) contradicts grouping.
    """
    m = re.escape(mark)
    if _count(text, rf"-?\d{{1,3}}({m}\d{{3}})+") == 0:
        return False
    if _count(text, rf"-?\d{{1,3}}({m}\d{{3}}){{2,}}") > 0:
        return True
    plain = text[text.str.fullmatch(r"-?\d+")].astype(int).abs()
    return bool(((plain >= 10) & (plain < 1000)).any() and (plain < 1000).all())


def _decimal_mark(table: pd.DataFrame, comma_separated: bool = False) -> tuple[str, str | None, bool]:
    """Decimal mark of the text numbers, a note when it had to be guessed, and whether any text number was seen.

    `12,5`, `12,5000`, `0,125` or `1234,567` settle it. `1,336` alone does not: a thousands separator or three
    decimals. A column that also holds plain integers (`892`) or several groups (`1,234,567`) shows a thousands
    separator. In a comma-separated file a `.` is the decimal mark: commas there cannot sit inside numbers.
    """
    columns = [table[c].map(lambda x: x.strip() if isinstance(x, str) else "").astype(str) for c in table.columns]
    # decimal for sure: not three digits after the mark, or a whole part a thousands group cannot have (0, 1234)
    strong = [
        sum(_count(t, rf"-?(\d+{m}(\d{{1,2}}|\d{{4,}})|(0|\d{{4,}}){m}\d{{3}})") for t in columns)
        for m in (r",", r"\.")
    ]
    if any(strong):
        return ("," if strong[0] > strong[1] else "."), None, True
    weak = [sum(_count(t, rf"-?\d{{1,3}}({m}\d{{3}})+") for t in columns) for m in (r",", r"\.")]
    if not any(weak):
        return ".", None, False
    mark = "," if weak[0] >= weak[1] else "."
    if mark == "." and comma_separated:
        return ".", None, True
    other = "." if mark == "," else ","
    example = next(str(v) for t in columns for v in t if re.fullmatch(rf"-?\d{{1,3}}({re.escape(mark)}\d{{3}})+", v))
    if any(_thousands_evidence(t, mark) for t in columns):
        note = (
            f"numbers such as {example!r} have exactly three digits after {mark!r}, and the same column holds "
            f"integers of 10 to 999 or several groups: {mark!r} read as a thousands separator; if it is a decimal "
            "mark, values are 1000x too large"
        )
        return other, note, True
    note = (
        f"every {mark!r} in numbers such as {example!r} is followed by exactly three digits: read as a decimal "
        f"mark; if it separates thousands, values are 1000x too small"
    )
    return mark, note, True


# --- timestamps ---------------------------------------------------------------------------------------------------

_DATE_TEXT = re.compile(r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}")
_OFFSET = re.compile(r"(?:Z|[+-]\d{2}:?\d{2})$")
_H24 = re.compile(r"(?<!\d)24:00(?::00)?")
_TIME = re.compile(r"(\d{1,2}):(\d{2})(?::(\d{2}))?")
_TIME_RANGE = re.compile(r"\d{1,2}:\d{2}(:\d{2})?\s*[-–à]\s*\d{1,2}:\d{2}")
_TIME_HINT = re.compile(r"time|heure|zeit|hora|uhrzeit|hour|tid")
_END_HINT = re.compile(r"(?<![a-z])(end|ending|to|until|fin|bis|ende)(?![a-z])")
_START_HINT = re.compile(r"(?<![a-z])(start|starting|from|begin|début|debut|von|ab)(?![a-z])")


def _regularity(stamps: pd.Series) -> float:
    """Share of steps between distinct stamps equal to the most common one: 1.0 for a clean series."""
    steps = pd.Series(stamps.dropna().unique()).diff().dropna()
    return 0.0 if steps.empty else float(steps.value_counts(normalize=True).iloc[0])


def _quiet_to_datetime(text: pd.Series, **kwargs: object) -> pd.Series:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pd.to_datetime(text, errors="coerce", **kwargs)  # type: ignore[call-overload]


def _parse_datetimes(column: pd.Series) -> tuple[pd.Series, bool, str | None] | None:
    """Date-times from a column of dates or date strings, NaT where a cell does not parse.

    Also: whether `24:00` was seen, and a note when day-first and month-first readings fit equally well.
    """
    cells = column[column.map(lambda c: not _is_empty(c))]
    if cells.empty:
        return None
    if cells.map(lambda c: isinstance(c, date)).mean() >= 0.9:
        return _quiet_to_datetime(column.where(column.map(lambda c: isinstance(c, date)))), False, None
    text = column.map(lambda c: c.strip() if isinstance(c, str) else None).astype("string")
    if text.str.contains(_DATE_TEXT).fillna(False).sum() < 0.9 * len(cells):
        return None
    late = text.str.contains(_H24).fillna(False)
    text = text.str.replace(_H24, "00:00", regex=True)
    aware = bool(text.str.contains(_OFFSET).fillna(False).mean() > 0.5)
    attempts = [
        _quiet_to_datetime(text, format="ISO8601", utc=aware),
        _quiet_to_datetime(text, dayfirst=True, utc=aware),
        _quiet_to_datetime(text, dayfirst=False, utc=aware),
    ]
    scores = [(int(p.notna().sum()), _regularity(p)) for p in attempts]
    best = scores.index(max(scores))
    parsed = attempts[best]
    note = None
    if best == 1 and scores[1] == scores[2] and not attempts[1].equals(attempts[2]):
        sample = text.dropna().iloc[0]
        note = (
            f"dates such as {sample!r} read day-first ({parsed.dropna().iloc[0]:%d %B %Y}); month-first fits the "
            "file equally well"
        )
    parsed = parsed.where(~late, parsed + pd.Timedelta(days=1))
    return parsed, bool(late.any()), note


def _excel_serials(numbers: pd.Series) -> pd.Series | None:
    """Excel serial date-times (days since 1899-12-30), if the numbers look like them; else None."""
    known = numbers.dropna()
    if len(known) < 3 or not known.between(20_000, 80_000).all():
        return None
    minutes = known.diff().dropna() * 1440
    if not (minutes > 0).mean() > 0.9 or not ((minutes - minutes.round()).abs() < 1 / 60).mean() > 0.9:
        return None
    if minutes.median() > 60:
        return None
    return (EXCEL_EPOCH + pd.to_timedelta(numbers, unit="D")).dt.round("s")


def _time_of_day(cell: object, numeric_ok: bool) -> pd.Timedelta | None:
    if isinstance(cell, datetime):
        return pd.Timedelta(hours=cell.hour, minutes=cell.minute, seconds=cell.second)
    if isinstance(cell, time):
        return pd.Timedelta(hours=cell.hour, minutes=cell.minute, seconds=cell.second)
    if numeric_ok and _is_number(cell) and 0 <= float(cell) < 1:  # type: ignore[arg-type]
        return pd.Timedelta(days=float(cell)).round("s")  # type: ignore[arg-type]
    if isinstance(cell, str) and (match := _TIME.match(cell.strip())):
        hours, minutes, seconds = match.groups()
        return pd.Timedelta(hours=int(hours), minutes=int(minutes), seconds=int(seconds or 0))
    return None


def _parse_times(column: pd.Series, hint: str) -> tuple[pd.Series, bool] | None:
    """Times of day as timedeltas; True when cells are ranges such as `00:00-00:15` (their start is used)."""
    cells = column[column.map(lambda c: not _is_empty(c))]
    if cells.empty or cells.map(lambda c: isinstance(c, str) and _DATE_TEXT.search(c) is not None).any():
        return None
    numeric_ok = bool(_TIME_HINT.search(hint))
    times = column.map(lambda c: _time_of_day(c, numeric_ok))
    known = times.dropna()
    if len(known) < 0.9 * len(cells) or known.nunique() < 2:
        return None
    ranges = cells.map(lambda c: isinstance(c, str) and _TIME_RANGE.match(c.strip()) is not None).mean() > 0.9
    return pd.to_timedelta(times), bool(ranges)


def _has_time_of_day(stamps: pd.Series) -> bool:
    known = stamps.dropna()
    return bool((known != known.dt.normalize()).any())


def _find_timestamps(table: pd.DataFrame, hints: dict[str, str], decimal: str) -> _Stamps:
    full: list[tuple[str, pd.Series, bool]] = []
    dates: list[tuple[str, pd.Series]] = []
    notes: dict[str, str] = {}
    for name in table.columns:
        parsed = _parse_datetimes(table[name])
        if parsed is None or parsed[0].notna().sum() < 0.5 * len(table):
            continue
        if parsed[2]:
            notes[name] = parsed[2]
        if _has_time_of_day(parsed[0]):
            full.append((name, parsed[0], parsed[1]))
        else:
            dates.append((name, parsed[0]))
    found = _pick_timestamps(table, hints, decimal, full, dates)
    found.notes = [notes[c] for c in found.columns if c in notes]
    return found


def _pick_timestamps(
    table: pd.DataFrame,
    hints: dict[str, str],
    decimal: str,
    full: list[tuple[str, pd.Series, bool]],
    dates: list[tuple[str, pd.Series]],
) -> _Stamps:
    if full:
        return _from_datetime_columns(full, hints)
    for name in table.columns:
        serials = _excel_serials(_to_number(table[name], decimal))
        if serials is not None:
            return _Stamps(serials, [name], f"Excel serial dates in {name!r}")
    if dates:
        return _from_date_and_time(table, dates[0], hints)
    raise ValueError(
        "no timestamp column found: no column holds date-times, Excel serial dates or a date plus a time "
        f"(columns: {', '.join(map(repr, table.columns))})"
    )


def _from_datetime_columns(full: list[tuple[str, pd.Series, bool]], hints: dict[str, str]) -> _Stamps:
    (name, stamps, late), *others = full
    found = _Stamps(stamps, [name], f"date-times in {name!r}")
    if late:
        found.ends_evidence = "some stamps read 24:00, which only an interval end can"
    if others:
        gap = (others[0][1] - stamps).dropna()
        if not gap.empty and (gap > pd.Timedelta(0)).all() and (gap == gap.iloc[0]).all():
            minutes = gap.iloc[0] / pd.Timedelta(minutes=1)
            found.starts_evidence = f"{others[0][0]!r} is always {minutes:g} minutes later, so {name!r} holds starts"
            found.columns.append(others[0][0])
    _header_evidence(found, hints[name])
    return found


def _from_date_and_time(table: pd.DataFrame, date_column: tuple[str, pd.Series], hints: dict[str, str]) -> _Stamps:
    name, days = date_column
    for other in table.columns:
        if other == name:
            continue
        parsed = _parse_times(table[other], hints[other])
        if parsed is None:
            continue
        times, ranges = parsed
        found = _Stamps(days + times, [name, other], f"dates in {name!r} plus times in {other!r}")
        if ranges:
            found.starts_evidence = f"{other!r} holds ranges such as {table[other].iloc[0]!r}; their start is used"
        if (times == pd.Timedelta(days=1)).any():
            found.ends_evidence = f"{other!r} has 24:00, which only an interval end can be"
        _header_evidence(found, hints[other])
        return found
    raise ValueError(
        f"{name!r} holds dates without a time of day and no column holds the time: "
        "an hourly or sub-hourly file is needed"
    )


def _header_evidence(found: _Stamps, hint: str) -> None:
    if found.starts_evidence or found.ends_evidence:
        return
    if _END_HINT.search(hint):
        found.ends_evidence = f"the header {hint!r} names interval ends"
    elif _START_HINT.search(hint):
        found.starts_evidence = f"the header {hint!r} names interval starts"


# --- time zone, step, grid ----------------------------------------------------------------------------------------


def _span(step: pd.Timedelta) -> str:
    return f"{step / pd.Timedelta(minutes=1):g}-minute"


def _check_tz(local_tz: str) -> None:
    try:
        ZoneInfo(local_tz)
    except (ZoneInfoNotFoundError, ValueError) as error:
        raise ValueError(f"unknown time zone {local_tz!r}: give an IANA name such as 'Europe/Paris'") from error


def _chronological(table: pd.DataFrame, stamps: pd.Series, log: _Log) -> tuple[pd.DataFrame, pd.Series]:
    """Rows oldest first: the order of rows resolves the repeated hour of the autumn clock change."""
    steps = stamps.dropna().diff().dropna()
    if not steps.empty and (steps < pd.Timedelta(0)).mean() > 0.5:
        log.notes.append("rows run newest first; they were reversed")
        return table.iloc[::-1].reset_index(drop=True), stamps.iloc[::-1].reset_index(drop=True)
    return table, stamps


def _standard_offset(tz: str, year: int) -> pd.Timedelta:
    zone = ZoneInfo(tz)
    offsets = [datetime(year, month, 15, tzinfo=zone).utcoffset() or timedelta(0) for month in (1, 7)]
    return pd.Timedelta(min(offsets))


def _to_utc(stamps: pd.Series, tz: str, log: _Log) -> pd.Series:
    if stamps.dt.tz is not None:
        log.notes.append("timestamps carry their UTC offset; they were converted directly")
        return stamps.dt.tz_convert("UTC")
    known = stamps.notna()
    all_dst = np.ones(len(stamps), dtype=bool)
    nonexistent = known & stamps.dt.tz_localize(tz, ambiguous=all_dst, nonexistent="NaT").isna()
    ambiguous = known & stamps.dt.tz_localize(tz, ambiguous="NaT", nonexistent="shift_forward").isna()
    occurrence = stamps[ambiguous].groupby(stamps[ambiguous]).cumcount()
    if nonexistent.any() and not (occurrence > 0).any():
        offset = _standard_offset(tz, int(stamps[known].iloc[0].year))
        log.assumptions.append(
            f"naive timestamps include the hour a {tz} clock skips in spring and never repeat an autumn hour: read "
            f"as standard time all year (UTC{offset / HOUR:+g} h); a UTC export would be shifted by "
            f"{abs(offset / HOUR):g} h"
        )
        return (stamps - offset).dt.tz_localize("UTC")
    if nonexistent.any():
        log.warnings.append(f"{int(nonexistent.sum())} stamps fall in the spring clock-change gap; dropped")
    once = occurrence.groupby(stamps[ambiguous]).transform("size") == 1
    if once.any():
        log.warnings.append(
            f"{int(once.sum())} stamps of the repeated autumn hour appear only once; read as summer time, so the "
            "winter-time hour after them is missing (unless the file is on standard time all year)"
        )
    if (occurrence == 1).any():
        log.assumptions.append("at the autumn clock change, the first of two equal stamps was read as summer time")
    dst = all_dst.copy()
    dst[np.flatnonzero(ambiguous.to_numpy())] = (occurrence == 0).to_numpy()
    utc = stamps.dt.tz_localize(tz, ambiguous=dst, nonexistent="NaT").dt.tz_convert("UTC")
    note = _zone_note(stamps, utc, tz, confirmed=not once.any())
    (log.notes if note.endswith("clock changes match") else log.assumptions).append(note)
    return utc


def _zone_note(stamps: pd.Series, utc: pd.Series, tz: str, confirmed: bool) -> str:
    """How naive stamps were placed in time, and what a wrong guess would cost: always stated, never silent."""
    offsets = sorted(float(o) for o in ((stamps - utc.dt.tz_localize(None)) / HOUR).dropna().unique())
    if len(offsets) > 1:
        if confirmed:
            return f"naive timestamps read as local time in {tz}, with daylight saving: the file's clock changes match"
        span = "/".join(f"{o:+g}" for o in offsets)
        return (
            f"naive timestamps read as local time in {tz} with daylight saving (UTC{span} h); the autumn hour is not "
            "repeated, so a logger kept on standard time cannot be ruled out"
        )
    offset = offsets[0]
    standard = _standard_offset(tz, int(utc.dropna().iloc[0].year)) / HOUR
    risks = [f"a UTC export would be shifted by {abs(offset):g} h"] if offset else []
    if offset != standard:
        risks.append(f"a logger kept on standard time by {abs(offset - standard):g} h")
    risk = "; ".join(risks) if risks else "a UTC export would read the same"
    return (
        f"naive timestamps read as local time in {tz} with daylight saving (UTC{offset:+g} h over this file); "
        f"nothing in the file confirms it: {risk}"
    )


def _time_step(utc: pd.Series) -> pd.Timedelta:
    distinct = pd.Series(utc.dropna().sort_values().unique())
    if len(distinct) < 3:
        raise ValueError("fewer than three distinct timestamps: not a time series")
    step = pd.Timedelta(distinct.diff().dropna().median()).round("s")
    if step > HOUR:
        raise ValueError(f"time step is {_span(step)}: the baseline needs hourly or finer readings")
    if WEEK % step != pd.Timedelta(0):
        raise ValueError(f"time step {_span(step)} does not divide a week, so intervals of the week cannot be formed")
    return step


def _stamps_mark(found: _Stamps, local: pd.Series, step: pd.Timedelta, log: _Log) -> Literal["start", "end"]:
    if found.ends_evidence:
        log.assumptions.append(f"stamps mark interval ends ({found.ends_evidence}); moved back one step")
        return "end"
    if found.starts_evidence:
        log.assumptions.append(f"stamps mark interval starts ({found.starts_evidence})")
        return "start"
    first, last = local.min(), local.max()
    first_tod, last_tod = first - first.normalize(), last - last.normalize()
    if first_tod == step and last_tod == pd.Timedelta(0):
        log.assumptions.append(
            f"stamps mark interval ends: the file runs from {first:%H:%M} to {last:%H:%M}, whole days ending at "
            "midnight; moved back one step"
        )
        return "end"
    if first_tod == pd.Timedelta(0) and last_tod == pd.Timedelta(days=1) - step:
        log.assumptions.append(f"stamps mark interval starts: whole days from 00:00 to {last:%H:%M}")
        return "start"
    log.assumptions.append("nothing in the file says whether stamps mark interval starts or ends; assumed starts")
    return "start"


def _on_grid(utc: pd.Series, step: pd.Timedelta, tz: str, log: _Log) -> pd.Series:
    """Stamps rounded to the step, counted from local midnight (so half-hour UTC offsets keep their grid)."""
    first = utc.min()
    wall = first.tz_convert(tz).tz_localize(None)
    since_midnight = wall - wall.normalize()
    origin = first + round(since_midnight / step) * step - since_midnight
    position = ((utc - origin) / step).round()
    snapped = origin + step * position
    moved = int((snapped != utc).sum())
    if moved:
        log.warnings.append(f"{moved} stamps were off the {_span(step)} grid by less than half a step; snapped to it")
    return snapped


# --- columns ------------------------------------------------------------------------------------------------------

_UNITS = (
    (re.compile(r"(?<![a-z])kw\s*/\s*h(?![a-z])"), _Unit("kW/h (read as kWh)", 1.0, False)),
    (re.compile(r"(?<![a-z])mwh(?![a-z])"), _Unit("MWh", 1000.0, False)),
    (re.compile(r"(?<![a-z])kwh(?![a-z])"), _Unit("kWh", 1.0, False)),
    (re.compile(r"(?<![a-z])wh(?![a-z])"), _Unit("Wh", 0.001, False)),
    (re.compile(r"(?<![a-z])mw(?![a-z/])"), _Unit("MW", 1000.0, True)),
    (re.compile(r"(?<![a-z])kw(?![a-z/])"), _Unit("kW", 1.0, True)),
    (re.compile(r"[(\[]\s*w\s*[)\]]"), _Unit("W", 0.001, True)),
)
_NOT_ENERGY = re.compile(
    r"kvar|reactive|réactive|blind|volt|[(\[]\s*(v|kv|a|ma)\s*[)\]]|(?<![a-z])(amps?|ampere|hz|pf)(?![a-z])|current|"
    r"courant|stromstärke|cos ?phi|"
    r"power factor|frequen|price|prix|cost|coût|€|eur(?![a-z])|\$|%|percent|humid|co2|wind|solar|irradi|w/m|"
    r"pressure|pression|(?<![a-z])(id|status|flag|quality|code)(?![a-z])"
)
_ENERGY_WORD = re.compile(
    r"energ|énerg|consum|conso|verbrauch|consumo|forbruk|forbrug|förbrukning|load|charge|active|wirk|import|"
    r"usage|elec|élec|heat|chaleur|wärme|gas|gaz|cool|froid"
)
_HELPER = re.compile(
    r"(?<![a-z])(pas|steps?|intervals?|intervalle|periods?|p[ée]riode|slot|hours?|hr|heures?|stunde|time|zeit|"
    r"days?|dow|weekday|day of week|jours?|tag|wochentag|dag|ukedag|months?|mois|monat|m[åa]ned|years?|ann[ée]e|"
    r"jahr|[åa]r|weeks?|semaine|woche|uke|minutes?|min|quarter|row|line|ligne|no|nr|num|number|n°)(?![a-z])"
)
_COUNTER_WORD = re.compile(r"index|cumul|counter|compteur|zähler|reading|register|relev|totali|meter read")
_TEMP_WORD = re.compile(
    r"temp|°\s*[cf]|º\s*[cf]|deg\s*[cf]|(?<![a-z])t_?out(?![a-z])|outdoor|outside|ambient|außen|aussen|"
    r"ext[ée]rieur|(?<![a-z])oat(?![a-z])|fahrenheit"
)
_NOT_OUTDOOR = re.compile(
    r"indoor|inside|room|int[ée]rieur|innen|supply|return|flow|water|eau|d[ée]part|retour|vorlauf|r[üu]cklauf|"
    r"setpoint|consigne|soll"
)
_FAHRENHEIT = re.compile(r"°\s*f|º\s*f|deg\s*f|fahrenheit")
_TYPES = (
    ("electricity", re.compile(r"elec|élec|strom|(?<![a-z])el(?![a-z])|wirk|active")),
    ("heat", re.compile(r"heat|chaleur|chauffage|wärme|district|fernw")),
    ("gas", re.compile(r"(?<![a-z])(gas|gaz)(?![a-z])")),
    ("cooling", re.compile(r"cool|froid|kälte|chill")),
)


@dataclass
class _Column:
    header: str
    hint: str
    numbers: pd.Series
    numeric_share: float


@dataclass
class _Context:
    step: pd.Timedelta
    ends: bool
    calendar: dict[str, pd.Series]
    """fields of each interval's local start (hour of day, weekday...) that a helper column may copy"""
    labelled: bool
    """some column names an energy unit or word: unlabelled columns are then not taken as energy"""
    named_temperature: bool
    """some column's header names an outdoor temperature: then no column is taken as one from its values alone"""


def _calendar(index: pd.DatetimeIndex, tz: str, step: pd.Timedelta) -> dict[str, pd.Series]:
    local = index.tz_convert(tz)
    slot = pd.Series((local.hour * 60 + local.minute) // int(step / pd.Timedelta(minutes=1)), index=index)
    fields = {
        "hour of day": local.hour,
        "weekday": local.day_of_week,
        "weekday (from 1)": local.day_of_week + 1,
        "day of month": local.day,
        "month": local.month,
        "year": local.year,
        "week number": local.isocalendar().week.to_numpy(),
    }
    series = {name: pd.Series(np.asarray(values, dtype=float), index=index) for name, values in fields.items()}
    return series | {"interval of the day": slot.astype(float), "interval of the day (from 1)": slot + 1.0}


def _has_energy_label(hint: str) -> bool:
    return bool((_unit(hint) or _ENERGY_WORD.search(hint)) and not _TEMP_WORD.search(hint))


def _unit(hint: str) -> _Unit | None:
    return next((unit for pattern, unit in _UNITS if pattern.search(hint)), None)


def _ignored(col: _Column, reason: str) -> tuple[ColumnReport, None]:
    return ColumnReport(column=col.header, role="ignored", reason=reason), None


def _temperature(col: _Column, log: _Log) -> tuple[ColumnReport, pd.Series | None]:
    """Outdoor air temperature in °C, or the reason the column is not one."""
    hinted = bool(_TEMP_WORD.search(col.hint))
    if hinted and _NOT_OUTDOOR.search(col.hint):
        return _ignored(col, "a temperature, but not outdoor air (indoor, supply, return or water)")
    values = col.numbers
    unit = "°C"
    if _FAHRENHEIT.search(col.hint):
        values, unit = (values - 32) * 5 / 9, "°F"
    known = values.dropna()
    inside = known.between(*TEMP_RANGE)
    if known.empty or inside.mean() < 0.95:
        return _ignored(col, f"named like a temperature, but {1 - inside.mean():.0%} of values are outside -40..45 °C")
    why = f"header names a temperature; {inside.mean():.0%} of values in -40..45 °C"
    if not hinted:
        why = "no header hint, but values are all within -40..45 °C and change smoothly, as air temperature does"
        log.warnings.append(f"{col.header!r} was taken as outdoor temperature from its values alone; check it")
    if (~inside).any():
        log.warnings.append(f"{int((~inside).sum())} temperatures outside -40..45 °C set to missing")
    report = ColumnReport(column=col.header, role="temperature", name="temp_c", unit=unit, reason=why)
    return report, values.where(values.between(*TEMP_RANGE))


def _looks_like_temperature(col: _Column, step: pd.Timedelta) -> bool:
    """All values in -40..45, varied, and changing by less than 2 degrees an hour."""
    known = col.numbers.dropna()
    if known.nunique() < 10 or not known.between(*TEMP_RANGE).all():
        return False
    return float(col.numbers.diff().abs().median()) * (HOUR / step) < 2.0


def _calendar_field(col: _Column, calendar: dict[str, pd.Series]) -> str | None:
    """The calendar field the values copy, if any; a field constant over the file (the month of a January) is no
    evidence, since any flat column would match it."""
    known = col.numbers.notna()
    for name, field_values in calendar.items():
        if field_values[known].nunique() >= 2 and (col.numbers[known] == field_values[known]).mean() >= 0.95:
            return name
    return None


def _is_counter(values: pd.Series, hint: str) -> bool:
    steps = values.diff().dropna()
    if len(steps) < 10:
        return False
    tolerance = 0.05 if _COUNTER_WORD.search(hint) else 0.01
    return bool((steps < 0).mean() <= tolerance and (steps > 0).mean() >= 0.5)


def _counter_to_intervals(values: pd.Series, ends: bool, header: str, log: _Log) -> pd.Series:
    """Consumption per interval from cumulative readings; a drop leaves its interval missing."""
    # a reading is the total at its instant: at an interval's start (start stamps) or at its end (end stamps)
    intervals = values.diff() if ends else values.shift(-1) - values
    resets = list(intervals.index[intervals < 0])
    if resets:
        shown = ", ".join(f"{t:%Y-%m-%d %H:%M}" for t in resets[:5]) + (" ..." if len(resets) > 5 else "")
        log.warnings.append(
            f"counter {header!r} fell {len(resets)} time(s) (reset or meter swap) at {shown} UTC; "
            "the consumption of those intervals is unknown and left missing"
        )
    drops = f" except at {len(resets)} drop(s)" if resets else ""
    log.assumptions.append(
        f"{header!r} never decreases{drops}: read as a cumulative counter, each reading the total at its stamp; "
        "converted to differences between consecutive readings"
    )
    return intervals.where(intervals >= 0)


def _magnitude_unit(values: pd.Series, step: pd.Timedelta, header: str, log: _Log) -> _Unit:
    """Wh or kWh for a column with no unit: an ambiguity, settled by magnitude and always reported."""
    per_hour = float(values.dropna().median()) * (HOUR / step)
    question = f"{header!r}: Wh or kWh? No unit in the header"
    if per_hour > WH_PER_HOUR_ABOVE:
        log.assumptions.append(
            f"{question}; a median of {per_hour:,.0f} per hour is implausible as kWh, so Wh assumed; if the meter "
            "reads kWh, values are 1000x too small"
        )
        return _Unit("Wh (assumed from magnitude)", 0.001, False)
    log.assumptions.append(
        f"{question}; kWh assumed (median {per_hour:,.1f} per hour); if the meter reads Wh, values are 1000x too large"
    )
    return _Unit("kWh (assumed)", 1.0, False)


def _energy(col: _Column, step: pd.Timedelta, ends: bool, log: _Log) -> tuple[ColumnReport, pd.Series]:
    unit = _unit(col.hint)
    if unit and "read as" in unit.label:
        log.assumptions.append(
            f"{col.header!r}: 'kW/h' is not a unit; read as kWh per interval (if it means average kW, multiply by "
            f"{step / HOUR:g})"
        )
    values = col.numbers
    kind: Kind = "interval"
    why = [f"{col.numeric_share:.0%} numeric, {(values.dropna() >= 0).mean():.0%} non-negative"]
    if unit and unit.power:
        kind = "power"
        values = values * (step / HOUR)
        why.append(f"header gives {unit.label}, a power: average over each interval x {step / HOUR:g} h")
        log.assumptions.append(f"{col.header!r} ({unit.label}) is the average power over each interval")
    elif _is_counter(values, col.hint):
        kind = "counter"
        values = _counter_to_intervals(values, ends, col.header, log)
        why.append("never decreases except at resets: a cumulative counter, converted to differences")
    if unit is None:
        unit = _magnitude_unit(values, step, col.header, log)
    elif not unit.power:
        why.append(f"header gives {unit.label}")
    report = ColumnReport(
        column=col.header, role="energy", name=col.header, unit=unit.label, kind=kind, reason="; ".join(why)
    )
    return report, values * unit.to_kwh


def _classify(col: _Column, ctx: _Context, log: _Log) -> tuple[ColumnReport, pd.Series | None]:
    """The rules run in this order; the first that applies decides the column's role."""
    if col.numeric_share < 0.8 or col.numbers.notna().sum() == 0:
        return _ignored(col, f"not numeric ({col.numeric_share:.0%} of cells are numbers)")
    if _TEMP_WORD.search(col.hint):
        return _temperature(col, log)
    if _NOT_ENERGY.search(col.hint) and not _unit(col.hint):
        return _ignored(col, "header names something other than energy (reactive, electrical, price, weather...)")
    if _has_energy_label(col.hint):
        return _energy(col, ctx.step, ctx.ends, log)
    if _HELPER.search(col.hint):
        return _ignored(col, "header names a time field (step, hour, day, week...), not energy")
    if field_name := _calendar_field(col, ctx.calendar):
        return _ignored(col, f"values equal the {field_name} of each row: a helper column, not energy")
    guess = _looks_like_temperature(col, ctx.step) and (ctx.labelled or bool((col.numbers < 0).any()))
    if guess and not ctx.named_temperature:  # a guess never displaces a named temperature
        return _temperature(col, log)
    if ctx.labelled:
        known = col.numbers.dropna()
        if (known >= 0).mean() >= 0.9 and known.nunique() > 3:
            log.warnings.append(
                f"{col.header!r} has no unit or energy word while other columns name theirs, so it is not used; "
                "if it is a meter, name its unit in the header"
            )
        return _ignored(col, "no unit or energy word, while other columns name theirs: not taken as energy")
    return _unlabelled_energy(col, ctx, log)


def _unlabelled_energy(col: _Column, ctx: _Context, log: _Log) -> tuple[ColumnReport, pd.Series | None]:
    known = col.numbers.dropna()
    if known.nunique() <= 3:
        values = ", ".join(f"{v:g}" for v in sorted(known.unique()))
        log.warnings.append(
            f"{col.header!r} takes only the values {values} over the whole file: not used as energy; if it is a "
            "meter, it is stuck or flat"
        )
        return _ignored(col, f"no unit or energy word, and only {known.nunique()} distinct value(s)")
    if (known >= 0).mean() < 0.9:
        return _ignored(col, "no unit or energy word in the header, and not mostly non-negative")
    doubt = " Its values would also fit a temperature." if _looks_like_temperature(col, ctx.step) else ""
    log.assumptions.append(
        f"{col.header!r} has no unit or energy word, and no other column has one: taken as energy because it is "
        f"numeric and mostly non-negative.{doubt}"
    )
    return _energy(col, ctx.step, ctx.ends, log)


def _energy_type(hint: str) -> str | None:
    return next((kind for kind, pattern in _TYPES if pattern.search(hint)), None)


def _label_rank(hint: str) -> int:
    """2: the header gives an energy unit; 1: an energy word; 0: neither."""
    return 2 if _unit(hint) else 1 if _ENERGY_WORD.search(hint) else 0


def _primary_meters(reports: list[ColumnReport], hints: dict[str, str], log: _Log) -> dict[str, str]:
    """Energy type -> column. Columns with a unit come first, so an unlabelled one never takes a type before them."""
    meters: dict[str, str] = {}
    untyped: list[str] = []
    energy = [r for r in reports if r.role == "energy" and r.name is not None]
    for report in sorted(energy, key=lambda r: -_label_rank(hints[r.column])):
        if report.name is None:
            continue
        kind = _energy_type(hints[report.column])
        if kind and kind not in meters:
            meters[kind] = report.name
        else:
            untyped.append(report.name)
    for name in untyped:
        if "electricity" in meters:
            meters[name] = name
        elif len(energy) == 1 and _label_rank(hints[name]):
            meters["electricity"] = name
            log.notes.append(f"{name!r}, the only meter, names energy but no type: filed as electricity")
        else:
            meters["electricity"] = name
            log.assumptions.append(f"{name!r} names no energy type; taken as the electricity meter")
    return meters


# --- assembly -----------------------------------------------------------------------------------------------------


def _regular_frame(numbers: pd.DataFrame, utc: pd.Series, step: pd.Timedelta) -> tuple[pd.DataFrame, dict[str, int]]:
    """Numbers on a regular UTC index; counts of duplicate and conflicting rows dropped and intervals filled."""
    frame = numbers.set_axis(pd.DatetimeIndex(utc), axis=0)
    frame.index.name = "utc"
    exact = frame.reset_index().duplicated().to_numpy()
    frame = frame[~exact]
    conflict = frame.index.duplicated(keep="first")
    frame = frame[~conflict].sort_index()
    index = frame.index
    assert isinstance(index, pd.DatetimeIndex)
    full = pd.date_range(index[0], index[-1], freq=step, name=None)
    counts = {
        "duplicate": int(exact.sum()),
        "conflicting": int(conflict.sum()),
        "missing": len(full) - len(frame),
    }
    return frame.reindex(full), counts


def ingest(
    path: str | Path, local_tz: str, country: str | None = None, site_id: str | None = None
) -> tuple[Site, IngestReport]:
    """Read an unknown hourly or sub-hourly meter export into a `Site`, with a report of every assumption.

    Raises ValueError, with a message meant for the person who sent the file, when it cannot be used.
    """
    path = Path(path)
    _check_tz(local_tz)
    log = _Log()
    raw = _read(path)
    table, hints, header_row = _split_header(raw.cells)
    found = _find_timestamps(table, hints, _decimal_mark(table)[0])  # the mark matters here only for Excel serials
    log.assumptions.extend(found.notes)
    table, stamps = _chronological(table, found.values, log)

    utc = _to_utc(stamps, local_tz, log)
    usable = utc.notna().to_numpy()
    step = _time_step(utc)
    local = utc[usable].dt.tz_convert(local_tz).dt.tz_localize(None)
    mark = _stamps_mark(found, local, step, log)
    utc = _on_grid(utc[usable], step, local_tz, log) - (step if mark == "end" else pd.Timedelta(0))

    others = [c for c in table.columns if c not in found.columns]
    # decided on the rows with a timestamp, so footers and totals do not vote; Excel too: numbers may be text
    decimal, decimal_note, text_numbers = _decimal_mark(table.loc[usable, others], raw.separator == "comma")
    if decimal_note:
        log.assumptions.append(decimal_note)
    numbers = pd.DataFrame({c: _to_number(table[c], decimal) for c in others}, index=table.index)[usable]
    frame, counts = _regular_frame(numbers.reset_index(drop=True), utc.reset_index(drop=True), step)

    reports = [ColumnReport(column=c, role="timestamp", reason=found.how) for c in found.columns]
    energy: dict[str, pd.Series] = {}
    temperature: pd.Series | None = None
    index = frame.index
    assert isinstance(index, pd.DatetimeIndex)
    ctx = _Context(
        step=step,
        ends=mark == "end",
        calendar=_calendar(index, local_tz, step),
        labelled=any(_has_energy_label(hints[c]) for c in others),
        named_temperature=any(_TEMP_WORD.search(hints[c]) and not _NOT_OUTDOOR.search(hints[c]) for c in others),
    )
    for name in others:
        share = int(numbers[name].notna().sum()) / max(1, _filled(table[name][usable]))
        report, values = _classify(_Column(name, hints[name], frame[name], share), ctx, log)
        if report.role == "temperature" and temperature is not None:
            report = ColumnReport(column=name, role="ignored", reason="a second named temperature; the first is used")
        elif report.role == "temperature":
            temperature = values
        elif report.role == "energy" and values is not None:
            energy[name] = values
        reports.append(report)
    if not energy:
        details = "; ".join(f"{r.column!r}: {r.reason}" for r in reports if r.role != "timestamp")
        raise ValueError(f"no numeric energy column found ({details or 'no column besides the timestamps'})")

    meta = SiteMeta(
        site_id=site_id or path.stem,
        source=f"customer file {path.name}",
        local_tz=local_tz,
        country=country,
        primary_meters=_primary_meters(reports, hints, log),
        attributes={"file": path.name} | ({"sheet": raw.sheet} if raw.sheet else {}),
    )
    weather = pd.DataFrame({"temp_c": temperature if temperature is not None else np.nan}, index=index).astype(float)
    if temperature is None:
        log.warnings.append("no outdoor temperature column; weather is empty and baselines fit without it")
    site = Site(meta=meta, energy=pd.DataFrame(energy, index=index).astype(float), weather=weather, interval=step)

    report = IngestReport(
        source=path.name,
        file_format=raw.file_format,
        encoding=raw.encoding,
        separator=raw.separator,
        decimal=decimal if raw.file_format == "csv" or text_numbers else None,
        sheet=raw.sheet,
        header_row=header_row,
        timestamp=found.how,
        stamps_mark=mark,
        interval_minutes=step / pd.Timedelta(minutes=1),
        start=index[0].to_pydatetime(),
        end=index[-1].to_pydatetime(),
        rows_read=len(table),
        rows_unparseable=int((~usable).sum()),
        rows_duplicate=counts["duplicate"],
        rows_conflicting=counts["conflicting"],
        intervals_missing=counts["missing"],
        columns=reports,
        assumptions=log.assumptions,
        warnings=log.warnings,
        notes=log.notes,
    )
    return site, report
