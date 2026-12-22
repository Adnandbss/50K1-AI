"""What the MCP server does, without the protocol: open a customer's file, run the analysis tools on it, check a report.

Each `load_file` opens an investigation (i1, i2, ...) with its own data, period and results. Every later call names
the investigation it is about, so an answer can never come from another file than the one meant. Results get refs
(r1, r2, ...) as in the agent's loop, errors included, and `check_report` holds a report written by the host's model to
the guardrail the agent's own reports go through: evidence copies the results, and every number is found in them.

The analysis tools are the agent's, called as they are; nothing here changes what they compute. They were built on
hourly data and call "per hour" what is per reading, so a finer file is summed to hourly values before they see it.
"""

from __future__ import annotations

import csv
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
from python_calamine import CalamineError

from edrift.agent import prompts
from edrift.agent.report import REPORT_SCHEMA, SUBMIT, check
from edrift.agent.tools import SPECS, Toolbox, ToolSpec, schema
from edrift.analysis.calendar import holiday_calendar
from edrift.analysis.context import Document
from edrift.analysis.workspace import ToolError
from edrift.bench.cases import QUESTION, CaseData, Request
from edrift.data.ingest import ingest
from edrift.data.site import Site

JsonObject = dict[str, Any]
FILE_TYPES = (".csv", ".txt", ".tsv", ".xlsx", ".xls", ".xlsm")
DEFAULT_PERIOD = timedelta(weeks=6)
"""the investigated period when none is given: the last six weeks of the file"""
SEARCH_RESULTS = 5

HOUR = pd.Timedelta(hours=1)
SITE_ID = "this site"
"""in the question instead of the file's name: a report may repeat the question's figures, and a name can hold any"""
NO_OCCUPANCY = (
    "the reference could not tell occupied from idle hours (usual without an outdoor temperature), so every hour "
    "counts as idle: ignore the occupied and unoccupied figures of gap_by_hour and night_baseload, and use the gap by "
    "hour and day type instead"
)

INVESTIGATION: JsonObject = {"type": "string", "description": "the investigation's id, as load_file gave it (i1, ...)"}
LOAD_FILE = ToolSpec(
    "load_file",
    "Open a meter export (CSV or Excel, hourly or finer) from this computer and start an investigation on it. The "
    "columns, units, dates and time step are found automatically; the result lists every assumption made: show them "
    "to the user, a wrong one changes the numbers. At least 8 weeks of readings are needed before the period, 12 "
    "months for a good reference. Returns the investigation's id, which every other tool needs, and how to report. "
    "To look at another period, meter or file, call it again.",
    {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "absolute path of the file on this computer"},
            "timezone": {"type": "string", "description": "IANA time zone of the site, e.g. Europe/Paris"},
            "country": {
                "type": "string",
                "description": "two-letter country code, for public holidays; only NO (Norway) has a calendar so far",
            },
            "start": {"type": "string", "description": "first local day to investigate, YYYY-MM-DD (with end)"},
            "end": {
                "type": "string",
                "description": "last local day to investigate, YYYY-MM-DD; without start and end, the last six weeks",
            },
            "meter": {"type": "string", "description": "which meter, by name or column, if there are several"},
            "notes_path": {
                "type": "string",
                "description": "optional CSV of work orders, calendar entries or operator notes, with columns date "
                "(YYYY-MM-DD, time optional), text and, if known, source",
            },
        },
        "required": ["path", "timezone"],
        "additionalProperties": False,
    },
)
CHECK = "check_report"
CHECK_REPORT = ToolSpec(
    CHECK,
    "Check your report before showing it to the user: every piece of evidence must copy a result of this "
    "investigation, and every number must be found in the results it cites. If it is not accepted, the problems say "
    "what to fix; correct the report and check it again. Never present a report that was not accepted as checked. It "
    "checks that the numbers come from the results, not that the conclusion is right.",
    {
        **REPORT_SCHEMA,
        "properties": {"investigation": INVESTIGATION, **REPORT_SCHEMA["properties"]},
        "required": ["investigation", *REPORT_SCHEMA["required"]],
    },
)
EXPECTED = (
    "To say how much a load or an energy use rose, or what it should come back to, compare with the expected figures: "
    "they are for this period, its weather included when the file has a temperature. The reference ones, "
    "change_vs_reference included, are averages over the whole reference period, so part of the difference can be the "
    "season."
)
"""the agent's tools return both; a first trial in Claude Code quoted the reference one, 71 % where 44 % was the rise"""
WITH_BOTH = ("night_baseload", "weekday_weekend")
HOW_TO_REPORT = f"""{prompts.CAUSES}

{prompts.REPORTING.replace(SUBMIT, CHECK)}

{EXPECTED}

{prompts.DOCUMENTS}""".replace(
    f"Deliver your findings by calling {CHECK}, alone, once you are done; it ends the investigation.",
    f"Once you are done, call {CHECK} with your findings; when it accepts them, give them to the user in plain words.",
)


def _on_investigation(spec: ToolSpec) -> ToolSpec:
    """An analysis tool as the server offers it: the investigation first, and only what has no default required."""
    properties = {"investigation": INVESTIGATION, **spec.input_schema["properties"]}
    required = ["investigation", *(["query"] if "query" in properties else [])]
    description = f"{spec.description} {EXPECTED}" if spec.name in WITH_BOTH else spec.description
    return ToolSpec(spec.name, description, {**schema(properties), "required": required})


TOOLS: tuple[ToolSpec, ...] = (LOAD_FILE, *(_on_investigation(s) for s in SPECS), CHECK_REPORT)


@dataclass
class Investigation:
    data: CaseData
    box: Toolbox
    results: dict[str, object] = field(default_factory=dict)


class Desk:
    """The investigations of one server process, in memory only. Not thread-safe: the server runs one call at a time."""

    def __init__(self) -> None:
        self.investigations: dict[str, Investigation] = {}

    def get(self, ident: object) -> Investigation:
        found = self.investigations.get(str(ident))
        if found is None:
            known = ", ".join(self.investigations) or "none yet, call load_file first"
            raise ToolError(f"no investigation {ident!r}; open: {known}")
        return found

    def run(self, name: str, args: Mapping[str, object]) -> JsonObject:
        """One call, as JSON-ready data. Raises ToolError for anything the caller should be told."""
        if name == LOAD_FILE.name:
            return self.load_file(**{k: str(v) for k, v in args.items()})
        given = dict(args)
        opened = self.get(given.pop("investigation", None))
        if name == CHECK:
            return check_report(opened, given)
        if name == "search_context":
            given.setdefault("k", SEARCH_RESULTS)
        ref = f"r{len(opened.results) + 1}"
        try:
            result = opened.box.run(name, given)
        except ToolError as e:
            opened.results[ref] = {"error": str(e)}  # citable by a refusal, like in the agent's loop
            raise ToolError(f"{ref}: {e}") from e
        opened.results[ref] = result
        return {"ref": ref, "result": result}

    def load_file(
        self, path: str, timezone: str, country: str = "", start: str = "", end: str = "", meter: str = "",
        notes_path: str = "",
    ) -> JsonObject:  # fmt: skip
        file = _readable(path)
        code = country.strip().upper() or None
        try:
            raw, found = ingest(file, timezone, code, site_id=SITE_ID)
        except (ValueError, OSError, CalamineError) as e:  # not a meter export, not allowed to read it, damaged
            raise ToolError(f"{file.name} cannot be used: {e}") from e
        site = hourly(raw)
        index = site.local_index()
        until = index[-1] + site.interval
        last = until.date() - timedelta(days=1)  # the last whole day
        if bool(start.strip()) != bool(end.strip()):
            raise ToolError("give both start and end, or neither for the last six weeks of the file")
        first_day = _day(start, "start") if start.strip() else last - DEFAULT_PERIOD + timedelta(days=1)
        last_day = _day(end, "end") if end.strip() else last
        if first_day <= index[-1].date() and last_day >= index[0].date():  # the question names days there are data for
            first_day, last_day = max(first_day, index[0].date()), min(last_day, index[-1].date())
        name = _meter_key(meter.strip(), site)
        question = QUESTION.format(meter=name, site=site.meta.site_id, start=first_day, end=last_day)
        freeze = until.tz_convert("UTC").to_pydatetime()
        request = Request(site_id=site.meta.site_id, meter=name, period_start=first_day, period_end=last_day,
                          freeze=freeze, question=question)  # fmt: skip
        notes = read_notes(_readable(notes_path), timezone) if notes_path.strip() else []
        data = CaseData(site=site, request=request, context=notes)
        box = Toolbox(data, documents=True)
        ws = box.workspace()  # from here on, what the data cannot answer raises now rather than at the first tool call
        ws.pick(None, None)
        reference = ws.describe(ws.reference)
        ident = f"i{len(self.investigations) + 1}"
        self.investigations[ident] = Investigation(data, box)
        assumptions = list(found.assumptions)
        if raw.interval < HOUR:
            assumptions.append(f"readings every {found.interval_minutes:g} minutes were summed to hours; an hour with "
                               "one of them missing is left out")  # fmt: skip
        if not ws.model.occupied.any():
            assumptions.append(NO_OCCUPANCY)
        if holiday_calendar(code) is None:
            assumptions.append("no public-holiday calendar for this site: a holiday is read as an ordinary day, so it "
                               "shows as a drop on a building that closes")  # fmt: skip
        return {
            "investigation": ident,
            "question": question,
            "meter": name,
            "meters_in_file": site.meta.primary_meters,
            "data": f"{index[0]:%Y-%m-%d %H:%M} to {until:%Y-%m-%d %H:%M} local time",
            "minutes_between_readings": found.interval_minutes,
            "investigated_period": ws.describe(ws.period),
            "reference_period": reference,
            "documents": len(notes),
            "rows": {
                "read": found.rows_read,
                "dropped_without_timestamp": found.rows_unparseable,
                "dropped_as_duplicates": found.rows_duplicate,
                "dropped_as_conflicting": found.rows_conflicting,
                "missing_intervals": found.intervals_missing,
                "hours_without_a_value": int(ws.load.isna().sum()),
            },
            "assumptions": assumptions,
            "warnings": found.warnings,
            "notes": found.notes,
            "columns": [c.model_dump(mode="json", exclude_none=True) for c in found.columns],
            "how_to_report": HOW_TO_REPORT,
        }


def hourly(site: Site) -> Site:
    """Quarter-hours and the like, summed to local clock hours. An hour with a reading missing is missing: a partial sum
    would look like a drop."""
    if site.interval >= HOUR:
        return site
    per_hour, rest = divmod(HOUR, site.interval)
    if rest:
        raise ToolError(f"readings every {site.interval} do not add up to hours")
    first = site.local_index()[0]
    past = (first.tz_convert("UTC").tz_localize(None) - first.tz_localize(None)) % HOUR  # 15 min in Nepal (+5:45)
    slots = {"rule": "h", "offset": past, "origin": "epoch"}
    energy = site.energy.resample(**slots).sum(min_count=int(per_hour))
    weather = site.weather.resample(**slots).mean()
    return Site(meta=site.meta, energy=energy, weather=weather, interval=HOUR)


def _meter_key(asked: str, site: Site) -> str:
    """The meter's key in the site, from its key or its column header, in any case; as asked if there is none."""
    meters = site.meta.primary_meters
    if not asked:
        return "electricity" if "electricity" in meters else next(iter(meters))
    same = asked.casefold()
    return next((k for k, column in meters.items() if same in (k.casefold(), column.casefold())), asked)


def check_report(opened: Investigation, raw: Mapping[str, object]) -> JsonObject:
    done = check(raw, opened.results, opened.box.tz, opened.data.request.question)
    return {
        "accepted": done.ok,
        "problems": done.problems,
        "numbers_cited": done.cited,
        "numbers_traced": done.traced,
    }


def _readable(path: str) -> Path:
    file = Path(path.strip()).expanduser()
    if file.suffix.lower() not in FILE_TYPES:
        raise ToolError(f"{file.name}: not a meter export; expected one of {', '.join(FILE_TYPES)}")
    if not file.is_file():
        raise ToolError(f"no file at {file.absolute()}")
    return file


def _day(text: str, name: str) -> date:
    try:
        return date.fromisoformat(text.strip())
    except ValueError:
        raise ToolError(f"{name} must be a date written YYYY-MM-DD, not {text!r}") from None


def read_notes(file: Path, tz: str) -> list[Document]:
    """The site's documents from a CSV with columns date, text and, if known, source. A date without a time or an offset
    is local; a row that cannot be read is an error with its number, never dropped in silence."""
    try:
        lines = file.read_text(encoding="utf-8-sig").splitlines(keepends=True)
    except UnicodeDecodeError:
        raise ToolError(f"{file.name}: save the notes as UTF-8 CSV") from None
    except OSError as e:
        raise ToolError(f"{file.name} cannot be read: {e}") from e
    header = lines[0] if lines else ""
    rows = csv.DictReader(lines, delimiter=max(",;\t", key=header.count), skipinitialspace=True)
    names = {(n or "").strip().lower(): n for n in rows.fieldnames or []}
    seen = Counter((n or "").strip().lower() for n in rows.fieldnames or [])
    if seen["date"] != 1 or seen["text"] != 1 or seen["source"] > 1:
        raise ToolError(f"{file.name}: the header needs one column date and one text (and source, if known)")
    notes = []
    for row in rows:
        where = f"{file.name}, line {rows.line_num}"
        if None in row:
            raise ToolError(f"{where}: more fields than the header; put a text that holds the separator in quotes")
        text = (row[names["text"]] or "").strip()
        stamp = (row[names["date"]] or "").strip()
        if not text and not stamp:
            continue
        if not text:
            raise ToolError(f"{where}: a date without a text")
        try:
            moment = datetime.fromisoformat(stamp)
            moment = (moment if moment.tzinfo else moment.replace(tzinfo=ZoneInfo(tz))).astimezone(UTC)
        except (ValueError, OverflowError):
            raise ToolError(f"{where}: {stamp!r} is not a date written YYYY-MM-DD") from None
        source = (row[names["source"]] or "").strip() if "source" in names else ""
        notes.append(Document(date=moment, source=source or "note", text=text))
    return notes
