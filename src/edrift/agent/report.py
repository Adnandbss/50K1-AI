"""The investigation report, which the model delivers by calling `submit_report`, and the guardrail on it.

The guardrail runs in code, before a report is accepted (criteria R2: an answer whose numbers cannot be traced is
rejected and counts as an abstention):

- every piece of evidence, for a cause kept or ruled out, names a result that exists (`ref`), a field of it
  (`field`, e.g. `gap_share` or `largest[0].hour`) and that field's value;
- evidence copies the value exactly, and never cites an error message as evidence for a cause;
- every number written in the report's text is found in the results the report cites as evidence (or in the
  energy manager's question), as written, rounded or without its sign; a percentage only as a share, a change or a
  ratio times 100; a time only as a time-of-day field. Not counted: full ISO dates (the model is told to write dates
  so; a time after one is still read, and a date in words counts its numbers, which pass as parts of a date in the
  cited results), refs of results that exist and a few stated constants;
- a diagnosis ranks one to five distinct causes, most likely first, with confidences between 0 and 1 that add up to
  at most 1, and the first one cites evidence; dates parse and end does not come before start; a refusal says why.

What it does not catch: a number written in words, or with a scale word or an exponent ("45 thousand", "45k",
"4.5e3" are read by their digits), a fraction (1/3 is read as 1 and 3), or a true number used to argue a wrong
point. A number written with little precision can match a value of a cited result by chance, and a few tokens match
almost anything ("0", "0 MWh"); `tools/measure_tracing.py` measures how often invented numbers pass. It
also rejects some true sentences: a space as thousands separator ("1 482"), a complement computed by the model (78.5 %
for 1 - 0.215). The evidence list, which ties a value to one field of one result, is the stronger check.
"""

from __future__ import annotations

import itertools
import math
import re
from collections.abc import Collection, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal
from zoneinfo import ZoneInfo

from pydantic import AwareDatetime, BaseModel, ValidationError

from edrift.bench.answer import Answer, Hypothesis
from edrift.bench.faults import EXPLAINED, FAULTS, Cause

SUBMIT = "submit_report"
CAUSES: tuple[Cause, ...] = (*FAULTS, *EXPLAINED)
MAX_HYPOTHESES = 5
CONFIDENCE_SLACK = 0.02
"""confidences may add up to 1 + this, for rounding"""

CAUSE_SCHEMA = {"type": "string", "enum": list(CAUSES)}
EVIDENCE_SCHEMA = {
    "type": "object",
    "properties": {
        "ref": {"type": "string", "description": "the result's ref, e.g. r3"},
        "field": {"type": "string", "description": "path to one value in it, e.g. gap_share or largest[0].hour"},
        "value": {
            "type": "string",
            "description": "the value at that path, copied as the result gives it: 0.044, 7, true, null, or text (an "
            "excerpt of 20 characters or more of a longer text is accepted)",
        },
    },
    "required": ["ref", "field", "value"],
    "additionalProperties": False,
}
REPORT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "status": {
            "type": "string",
            "enum": ["diagnosis", "abstain", "refuse"],
            "description": "diagnosis: ranked causes; abstain: the evidence does not separate the causes; refuse: "
            "the request cannot be answered with these data (no such meter, no readings in the period)",
        },
        "summary": {"type": "string", "description": "two to four sentences for the energy manager"},
        "hypotheses": {
            "type": "array",
            "description": "most likely first; one to five for a diagnosis",
            "items": {
                "type": "object",
                "properties": {
                    "cause": CAUSE_SCHEMA,
                    "confidence": {"type": "number", "description": "your probability that this is the cause, 0 to 1"},
                    "start": {
                        "type": "string",
                        "description": "local date (YYYY-MM-DD) or time (YYYY-MM-DDTHH:MM) it started to show, or "
                        "an empty string if not located",
                    },
                    "end": {
                        "type": "string",
                        "description": "when it stopped, if it stopped before the data end; otherwise an empty string",
                    },
                    "reasoning": {"type": "string", "description": "why, in one to three sentences"},
                    "evidence": {"type": "array", "items": EVIDENCE_SCHEMA},
                },
                "required": ["cause", "confidence", "start", "end", "reasoning", "evidence"],
                "additionalProperties": False,
            },
        },
        "rejected": {
            "type": "array",
            "description": "causes considered and ruled out (a cause is a hypothesis or ruled out, never both)",
            "items": {
                "type": "object",
                "properties": {
                    "cause": CAUSE_SCHEMA,
                    "reason": {"type": "string"},
                    "evidence": {
                        "type": "array",
                        "items": EVIDENCE_SCHEMA,
                        "description": "the values the reason rests on, cited as for a hypothesis",
                    },
                },
                "required": ["cause", "reason", "evidence"],
                "additionalProperties": False,
            },
        },
        "site_checks": {
            "type": "array",
            "items": {"type": "string"},
            "description": "what someone on site should check to confirm or rule out the first cause",
        },
        "refusal_reason": {
            "type": "string",
            "description": "why the request cannot be answered; an empty string unless refusing",
        },
    },
    "required": ["status", "summary", "hypotheses", "rejected", "site_checks", "refusal_reason"],
    "additionalProperties": False,
}
SUBMIT_TOOL = {
    "name": SUBMIT,
    "description": "Deliver the investigation report. Call it once, alone, when you are done: it ends the "
    "investigation. If the report fails a check, the error says what to fix and you get one chance to resubmit.",
    "input_schema": REPORT_SCHEMA,
    "strict": True,
}


class Evidence(BaseModel):
    ref: str
    field: str
    value: str


class ReportHypothesis(BaseModel):
    cause: Cause
    confidence: float
    start: str
    end: str
    reasoning: str
    evidence: list[Evidence]


class Rejected(BaseModel):
    cause: Cause
    reason: str
    evidence: list[Evidence]


class Report(BaseModel):
    status: Literal["diagnosis", "abstain", "refuse"]
    summary: str
    hypotheses: list[ReportHypothesis]
    rejected: list[Rejected]
    site_checks: list[str]
    refusal_reason: str

    def texts(self) -> Iterator[tuple[str, str]]:
        """Every free text of the report, with where it is (for the repair message)."""
        yield "summary", self.summary
        for k, h in enumerate(self.hypotheses):
            yield f"hypothesis {k + 1} ({h.cause})", h.reasoning
        for r in self.rejected:
            yield f"ruled out {r.cause}", r.reason
        for k, text in enumerate(self.site_checks):
            yield f"site check {k + 1}", text
        if self.refusal_reason:
            yield "refusal_reason", self.refusal_reason

    def evidence(self) -> Iterator[tuple[str, Evidence]]:
        for k, h in enumerate(self.hypotheses):
            for e in h.evidence:
                yield f"hypothesis {k + 1}", e
        for r in self.rejected:
            for e in r.evidence:
                yield f"ruled out {r.cause}", e


# --- numbers ----------------------------------------------------------------------------------------------------
# The only date form left out of the count is a full ISO date (2019-02-11), which cannot be mistaken for a quantity,
# and the model is told to write dates that way. A time after it is still read (2019-02-11 03:00 claims 03:00); a
# year-month (2019-02) and a date in words count their numbers like any figure: they pass when they are the year,
# month, day or time of a date in a cited result or the question. Earlier versions exempted dates in words and years
# by pattern; reviews kept finding sentences where the pattern swallowed a real figure ("In February 12 consecutive
# days..."), because what may follow a date cannot be listed.
ISO_DATE = re.compile(r"(?<![\d.,])\b((?:19|20)\d{2})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])(?:T(?=\d)|\b(?![.,]\d))")
"""a full ISO date; a time after it is left in place, to be read and traced as a time of day (2019-02-11 03:00)"""
ISO_TIME = re.compile(r"\b((?:19|20)\d{2})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])[T ]([01]\d|2[0-3]):([0-5]\d)")
CONSTANTS = re.compile(
    r"\bCO2\b|/m[23]\b|\bm[23]\b|\bISO\s?50001\b|\b24/7\b|\b24 hours a day\b|\b7 days a week\b"
    r"|\bbelow 15\s?°\s?C\b|\bQ[1-4]\b"
)
"""units, a standard's name, round-the-clock, the degree-day base as the tools state it ("below 15 °C"), quarters"""
TIME = re.compile(
    r"(?<![\d.,])\b(?:([01]?\d|2[0-3]):([0-5]\d)(?:\s?(am|pm)\b)?|(1[0-2]|0?[1-9])\s?(am|pm)\b)", re.IGNORECASE
)
NUMBER = re.compile(
    r"(?<!\d)(\.\d+|\d+(?:[.,]\d+)*)"
    r"(\s?(?:%|％|percentage points?\b|per\s?cent\b|pp\b))?(\s?MWh\b)?",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Cited:
    text: str
    value: float
    tolerance: float
    percent: bool
    hour: bool = False
    """a time of day, read as hours"""


def _parse(token: str) -> list[tuple[float, float]]:
    """A number token as (value, tolerance) pairs: commas and dots read as thousands or decimal separators where
    that is unambiguous (1,234.5 and 1.234,5 alike), otherwise each part counts as its own number. A whole number
    ending in zeros is read at its significant figures (about 1,500 for 1,482), within 5 % of it."""

    def plain(whole: str, fraction: str = "") -> tuple[float, float]:
        value = float(f"{whole or 0}.{fraction}" if fraction else whole)
        if fraction:
            return value, 0.5 * 10 ** -len(fraction)
        zeros = len(whole) - len(whole.rstrip("0")) if whole.strip("0") else 0
        return value, max(0.5, min(0.5 * 10**zeros, 0.05 * value))

    def grouped(groups: list[str]) -> bool:
        return 1 <= len(groups[0]) <= 3 and all(len(g) == 3 for g in groups[1:])

    if token.startswith("."):
        return [plain("0", token[1:])]
    if "," in token and "." in token:
        decimal = "," if token.rfind(",") > token.rfind(".") else "."
        thousands = "." if decimal == "," else ","
        whole, _, fraction = token.rpartition(decimal)
        groups = whole.split(thousands)
        if decimal not in whole and len(groups) > 1 and grouped(groups):
            return [plain("".join(groups), fraction)]
    elif "," in token:
        groups = token.split(",")
        if len(groups) > 1 and grouped(groups):
            return [plain("".join(groups))]
        if len(groups) == 2:
            return [plain(groups[0], groups[1])]  # a decimal comma: 0,87
    elif token.count(".") == 1:
        whole, fraction = token.split(".")
        return [plain(whole, fraction)]
    elif "." in token:
        groups = token.split(".")
        if grouped(groups):
            return [plain("".join(groups))]
    parts = re.split(r"[.,]", token)
    return [plain(part) for part in parts if part]


def numbers_in(text: str, refs: Collection[str] = ()) -> list[Cited]:
    """The figures in a text. Left out: full ISO dates (a time after one is read), refs of results that exist, and
    a few constants (units, ISO 50001, round-the-clock, the 15 °C degree-day base, quarters). Times count as hours
    (07:30 as 7.5, 5:15 pm as 17.25). Every other run of digits counts, glued to letters or not, a date in words
    included."""
    out: list[Cited] = []
    text = ISO_DATE.sub(" ", text)
    text = CONSTANTS.sub(" ", text)
    text = re.sub(r"\b[rdm]\d{1,3}\b", lambda m: " " if m.group(0) in refs else m.group(0), text)

    def hours(m: re.Match[str]) -> str:
        if m.group(1) is not None:
            hour, minute, half = int(m.group(1)), int(m.group(2)), m.group(3)
            tolerance = 1 / 120
        else:
            hour, minute, half = int(m.group(4)), 0, m.group(5)
            tolerance = 0.5
        if half:
            hour = hour % 12 + (12 if half.lower() == "pm" else 0)
        out.append(Cited(m.group(0), hour + minute / 60, tolerance, False, hour=True))
        return " "

    text = TIME.sub(hours, text)
    for m in NUMBER.finditer(text):
        percent, mwh = m.group(2) is not None, m.group(3) is not None
        for value, tolerance in _parse(m.group(1)):
            scale = 1000.0 if mwh else 1.0
            out.append(Cited(m.group(0).strip(), value * scale, tolerance * scale, percent))
    return out


def leaves(obj: object, key: str = "") -> Iterator[tuple[str, object]]:
    """Every value with the dotted path of the fields holding it (list items keep their list's path)."""
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            yield from leaves(v, f"{key}.{k}" if key else str(k))
    elif isinstance(obj, list | tuple):
        for v in obj:
            yield from leaves(v, key)
    else:
        yield key, obj


def relative(path: str) -> bool:
    """A field holding a relative value, which a report may write as a percentage (0.12 as 12 %): its name has the
    word share, change or ratio (a share's standard error too), it is the model's daily_error, or it is the value or
    standard error of a relative_* object (relative_gap_vs_cold.value). A heating slope's standard error is not one,
    nor a count of days."""
    parts = path.split(".")
    words = set(parts[-1].split("_"))
    if words & {"share", "change", "ratio"} or parts[-1] == "daily_error":
        return True
    return len(parts) > 1 and "relative" in parts[-2].split("_") and parts[-1] in ("value", "standard_error")


def hour_field(path: str) -> bool:
    """A field holding a time of day (start_hour, largest.hour), which a report may write as a time; kWh per hour and
    hour counts are not."""
    leaf = path.split(".")[-1]
    return leaf == "hour" or (leaf.endswith("_hour") and not leaf.endswith("per_hour"))


@dataclass(frozen=True)
class Known:
    value: float
    relative: bool
    hour: bool = False
    clock: bool = False
    """written as a time (11:47): matches only a time, never a plain number (12 is not 11:47)"""


def date_parts(text: str) -> list[Known]:
    """The year, month and day of every ISO date in a text, and its time of day: a report may repeat a date of a
    cited result or of the question in words ("3 February 2019 at 11:47")."""
    out = []
    for m in ISO_DATE.finditer(text):
        out += [Known(float(m.group(k)), False) for k in (1, 2, 3)]
    for m in ISO_TIME.finditer(text):
        out.append(Known(int(m.group(4)) + int(m.group(5)) / 60, False, hour=True, clock=True))
    return out


def corpus(results: Iterable[object], request: str = "") -> list[Known]:
    """Every number in the given results and the question: numeric values, figures inside text (a document, an
    error message), and the parts of their ISO dates. Figures in text keep the percentage they were written with; a
    numeric field may be read as a percentage only if it holds a relative value, as a time only if it holds one."""

    def from_text(text: str) -> list[Known]:
        figures = [Known(c.value / 100 if c.percent else c.value, c.percent, c.hour, c.hour) for c in numbers_in(text)]
        return figures + date_parts(text)

    out = from_text(request)
    for key, leaf in leaves(list(results)):
        if isinstance(leaf, bool) or leaf is None:
            continue
        if isinstance(leaf, int | float):
            if math.isfinite(leaf):
                out.append(Known(abs(float(leaf)), relative(key), hour_field(key)))
        elif isinstance(leaf, str):
            out += from_text(leaf)
    return out


def traced(cited: Cited, known: list[Known]) -> bool:
    """A plain number matches a known value as written or rounded; a percentage matches only a relative value (a
    share, a change, a ratio, or a figure written as a percentage), times 100; a time only a time of day."""
    tolerance = cited.tolerance + 1e-9
    if cited.hour:
        return any(k.hour and abs(k.value - cited.value) <= tolerance for k in known)
    if cited.percent:
        return any(k.relative and abs(100 * k.value - cited.value) <= tolerance for k in known)
    return any(not k.clock and abs(k.value - cited.value) <= tolerance for k in known)


def _normal(text: str) -> str:
    return " ".join(text.casefold().split()).strip(" .;:,")


def _same(cited: str, actual: object) -> bool:
    """Evidence must copy the value: a number equal to float noise, true or false, null, or the text (an excerpt of
    20 characters or more of a longer text counts)."""
    cited = cited.strip()
    if isinstance(actual, bool):
        return cited.casefold() == str(actual).casefold()
    if actual is None:
        return cited.casefold() in ("null", "none", "")
    if isinstance(actual, int | float):
        try:
            number = float(cited)
        except ValueError:
            return False
        return abs(number - float(actual)) <= 1e-9 * max(1.0, abs(float(actual)))
    whole, part = _normal(str(actual)), _normal(cited)
    return part == whole or (len(part) >= 20 and part in whole)


PATH = re.compile(r"[^.\[\]]+")


def lookup(result: object, path: str) -> object:
    """The value at a path like `largest[0].hour`; raises KeyError when there is none."""
    node = result
    for part in PATH.findall(path):
        if isinstance(node, Mapping) and part in node:
            node = node[part]
        elif isinstance(node, list) and part.isascii() and part.isdigit() and int(part) < len(node):
            node = node[int(part)]
        else:
            raise KeyError(part)
    return node


def _paths(node: object, path: str = "") -> Iterator[tuple[str, object]]:
    """Every value of a result with its full path, list indices included (largest[0].hour)."""
    if isinstance(node, Mapping):
        for k, v in node.items():
            yield from _paths(v, f"{path}.{k}" if path else str(k))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _paths(v, f"{path}[{i}]")
    else:
        yield path, node


def _is_error(result: object) -> bool:
    return isinstance(result, Mapping) and set(result) == {"error"}


def _holders(cited: Cited, refs: Iterable[str], results: Mapping[str, object], most: int = 3) -> list[str]:
    """Where an untraced number can be found among results the report does not cite, as ref.field = value, so the
    model can tell whether it is the figure it meant or a chance match."""
    found = []
    for ref in refs:
        for path, value in _paths(results[ref]):
            if isinstance(value, bool) or value is None:
                continue
            if isinstance(value, int | float):
                ok = math.isfinite(value) and traced(
                    cited, [Known(abs(float(value)), relative(path), hour_field(path))]
                )
            elif isinstance(value, str):
                ok = traced(cited, corpus([value]))
                value = value if len(value) <= 40 else value[:37] + "..."
            else:
                continue
            if ok:
                found.append(f"{ref}.{path} = {value}")
                if len(found) >= most:
                    return found
    return found


def _evidence_problem(e: Evidence, results: Mapping[str, object], status: str) -> str | None:
    """What is wrong with one piece of evidence, with a hint the model can act on; None when it holds."""
    if e.ref not in results:
        return f"no result with ref {e.ref!r}"
    result = results[e.ref]
    if _is_error(result) and status != "refuse":
        return f"{e.ref} is an error message, not evidence for a cause"
    path = e.field.removeprefix("result.")
    try:
        actual = lookup(result, path)
    except KeyError:
        return f"result {e.ref} has no field {e.field!r}"
    if isinstance(actual, Mapping | list):
        if not actual:  # an empty list or object is evidence of absence (no issue, no episode), cited as [] or {}
            empty = "[]" if isinstance(actual, list) else "{}"
            if e.value.strip() == empty:
                return None
            return f"{e.ref}.{e.field} is empty: to show that nothing was found, cite it with the value {empty}"
        inside = [p for p, _ in _paths(actual, path)][:3]
        return f"{e.ref}.{e.field} is not a single value; cite one value inside it, such as {', '.join(inside)}"
    if not _same(e.value, actual):
        hint = ""
        if isinstance(actual, str) and len(_normal(e.value)) >= 20:
            found = [p for p, v in _paths(result) if isinstance(v, str) and _normal(e.value) in _normal(v)]
            if found:
                hint = f" (that text is at {e.ref}.{found[0]})"
        return f"{e.ref}.{e.field} is {actual!r}, not {e.value!r}; copy it exactly{hint}"
    return None


# --- the check ----------------------------------------------------------------------------------------------------
@dataclass
class Check:
    report: Report | None
    problems: list[str] = field(default_factory=list)
    cited: int = 0
    traced: int = 0

    @property
    def ok(self) -> bool:
        return self.report is not None and not self.problems


def parse_time(text: str | None, tz: str) -> datetime | None:
    if text is None or not text.strip():
        return None
    moment = datetime.fromisoformat(text.strip())
    return moment if moment.tzinfo else moment.replace(tzinfo=ZoneInfo(tz))


def check(raw: Mapping[str, object], results: Mapping[str, object], tz: str, request: str = "") -> Check:
    """Parse a submitted report and list everything wrong with it. Numbers in the text are traced against the
    results the report cites as evidence (all results if it cites none: an abstention or a refusal), and the
    request; a number that only appears in a result the report does not cite must be cited first."""
    try:
        report = Report.model_validate(raw)
    except ValidationError as e:
        return Check(None, [f"the report does not match the schema: {e.errors()[0]['msg']}"])
    problems: list[str] = []
    refs = {e.ref for _, e in report.evidence() if e.ref in results}
    known = corpus([results[r] for r in sorted(refs)] if refs else list(results.values()), request)
    untraced: dict[str, list[str]] = {}
    cited = 0
    citable = [
        ref for ref in results
        if ref not in refs and not (_is_error(results[ref]) and report.status != "refuse")
    ]  # fmt: skip
    for where, text in report.texts():
        for c in numbers_in(text, set(results)):
            cited += 1
            if not traced(c, known):
                holders = _holders(c, citable, results)
                hint = f" ({' or '.join(holders)}, not cited)" if holders else " (in no result: computed?)"
                untraced.setdefault(where, []).append(c.text + hint)
    if untraced:
        scope = "the results this report cites as evidence" if refs else "any result"
        listed = "; ".join(f"{where}: {', '.join(dict.fromkeys(texts))}" for where, texts in untraced.items())
        problems.append(
            f"these numbers are not in {scope}: {listed}. Every number, in every part of the report, must come from a "
            "result cited as evidence somewhere in the report (a hypothesis or a ruled-out cause): cite the result "
            "it comes from, write it as the result gives it (rounded, without sign, or a share as a percentage), or "
            "leave it out. Write dates as YYYY-MM-DD (a time after it as HH:MM, without seconds): a date in words "
            "counts its numbers, and a time of day must be one a result gives (start_hour, largest[0].hour)."
        )
    for where, e in report.evidence():
        problem = _evidence_problem(e, results, report.status)
        if problem:
            problems.append(f"{where}: {problem}")
    for k, h in enumerate(report.hypotheses):
        try:
            start, end = parse_time(h.start, tz), parse_time(h.end, tz)
        except ValueError:
            problems.append(f"hypothesis {k + 1}: start and end must be YYYY-MM-DD or YYYY-MM-DDTHH:MM")
        else:
            if start and end and end < start:
                problems.append(f"hypothesis {k + 1}: end comes before start")
        if not 0 <= h.confidence <= 1:
            problems.append(f"hypothesis {k + 1}: confidence must be between 0 and 1")
    both = {h.cause for h in report.hypotheses} & {r.cause for r in report.rejected}
    if both:
        problems.append(f"{', '.join(sorted(both))}: a cause cannot be both kept and ruled out")
    if report.status == "diagnosis":
        causes = [h.cause for h in report.hypotheses]
        if not 1 <= len(causes) <= MAX_HYPOTHESES:
            problems.append(f"a diagnosis ranks 1 to {MAX_HYPOTHESES} causes")
        elif len(set(causes)) < len(causes):
            problems.append("each cause may appear once")
        elif not report.hypotheses[0].evidence:
            problems.append("the first cause must cite evidence")
        confidences = [h.confidence for h in report.hypotheses]
        if any(b > a for a, b in itertools.pairwise(confidences)):
            problems.append("rank the causes by confidence, highest first")
        if sum(confidences) > 1 + CONFIDENCE_SLACK:
            problems.append("the confidences of distinct causes cannot add up to more than 1")
    if report.status == "refuse" and not (report.refusal_reason or "").strip():
        problems.append("a refusal must say why (refusal_reason)")
    if not report.summary.strip():
        problems.append("the summary is empty")
    return Check(report, problems, cited=cited, traced=cited - sum(len(v) for v in untraced.values()))


def to_answer(case_id: str, outcome: Check | None, tz: str) -> Answer:
    """The benchmark's answer: the report if it passed the guardrail, an abstention otherwise."""
    if outcome is None or not outcome.ok or outcome.report is None:
        cited = outcome.cited if outcome else 0
        traced_ = outcome.traced if outcome else 0
        return Answer(case_id=case_id, status="abstain", numbers_cited=cited, numbers_traced=traced_)
    report = outcome.report
    hypotheses = [
        Hypothesis(cause=h.cause, confidence=h.confidence, start=_aware(h.start, tz), end=_aware(h.end, tz))
        for h in report.hypotheses
    ]
    return Answer(
        case_id=case_id, status=report.status, hypotheses=hypotheses if report.status == "diagnosis" else [],
        numbers_cited=outcome.cited, numbers_traced=outcome.traced,
    )  # fmt: skip


def _aware(text: str | None, tz: str) -> AwareDatetime | None:
    return parse_time(text, tz)
