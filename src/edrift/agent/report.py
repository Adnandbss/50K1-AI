"""The investigation report, which the model delivers by calling `submit_report`, and the guardrail on it.

The guardrail runs in code, before a report is accepted (criteria R2: an answer whose numbers cannot be traced is
rejected and counts as an abstention):

- every piece of evidence names a result that exists (`ref`), a field of it (`field`, e.g. `gap_share` or
  `largest[0].hour`) and that field's value;
- evidence copies the value exactly, and never cites an error message as evidence for a cause;
- every number written in the report's text is found in the results the report cites as evidence (or in the
  request), as written, rounded or without its sign; a percentage only as a share, a change or a ratio times 100.
  Dates, times, a year written after a word that says it is one ("in 2019"), result refs and two units (CO2, m2)
  are not counted as numbers;
- a diagnosis ranks one to five distinct causes, most likely first, with confidences between 0 and 1 that add up to
  at most 1, and the first one cites evidence; dates parse and end does not come before start; a refusal says why.

What it does not catch: a number written in words, or a true number used to argue a wrong point. And a number
written with little precision can match a value of a cited result by chance; `tools/measure_tracing.py` measures how
often. The evidence list, which ties a value to one field of one result, is the stronger check.
"""

from __future__ import annotations

import itertools
import math
import re
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal
from zoneinfo import ZoneInfo

from pydantic import AwareDatetime, BaseModel, ValidationError

from edrift.agent.tools import nullable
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
            "anyOf": [{"type": "number"}, {"type": "string"}, {"type": "boolean"}, {"type": "null"}],
            "description": "the value at that path, as the result gives it",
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
                    "start": nullable(
                        {"type": "string"}, "local date (YYYY-MM-DD) or time (YYYY-MM-DDTHH:MM) it started to show"
                    ),
                    "end": nullable({"type": "string"}, "when it stopped, if it stopped before the data end"),
                    "reasoning": {"type": "string", "description": "why, in one to three sentences"},
                    "evidence": {"type": "array", "items": EVIDENCE_SCHEMA},
                },
                "required": ["cause", "confidence", "start", "end", "reasoning", "evidence"],
                "additionalProperties": False,
            },
        },
        "rejected": {
            "type": "array",
            "description": "causes considered and ruled out",
            "items": {
                "type": "object",
                "properties": {"cause": CAUSE_SCHEMA, "reason": {"type": "string"}},
                "required": ["cause", "reason"],
                "additionalProperties": False,
            },
        },
        "site_checks": {
            "type": "array",
            "items": {"type": "string"},
            "description": "what someone on site should check to confirm or rule out the first cause",
        },
        "refusal_reason": nullable({"type": "string"}, "why the request cannot be answered; null unless refusing"),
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
    value: float | str | bool | None


class ReportHypothesis(BaseModel):
    cause: Cause
    confidence: float
    start: str | None
    end: str | None
    reasoning: str
    evidence: list[Evidence]


class Rejected(BaseModel):
    cause: Cause
    reason: str


class Report(BaseModel):
    status: Literal["diagnosis", "abstain", "refuse"]
    summary: str
    hypotheses: list[ReportHypothesis]
    rejected: list[Rejected]
    site_checks: list[str]
    refusal_reason: str | None

    def texts(self) -> Iterator[str]:
        yield self.summary
        for h in self.hypotheses:
            yield h.reasoning
        for r in self.rejected:
            yield r.reason
        yield from self.site_checks
        if self.refusal_reason:
            yield self.refusal_reason


# --- numbers ----------------------------------------------------------------------------------------------------
MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
NOT_DATA = re.compile(
    r"\d{4}-\d{2}-\d{2}(?:[T ]\d{1,2}:\d{2}(?::\d{2})?)?"  # ISO dates and times
    r"|\b\d{1,2}[./]\d{1,2}[./]\d{2,4}\b"  # 04.03.2019, 4/3/19
    r"|\b\d{1,2}:\d{2}\b"  # 07:00
    rf"|\b\d{{1,2}}(?:st|nd|rd|th)?\s+{MONTH}(?:\s+\d{{4}})?"  # 11 February (2019)
    rf"|\b{MONTH}\s+\d{{1,2}}(?:st|nd|rd|th)?\b(?:,?\s+\d{{4}})?"  # February 11(, 2019)
    rf"|\b(?:in|since|until|before|after|during|through|year|winter|spring|summer|autumn|fall|{MONTH})\s+"
    r"(?:19|20)\d{2}\b(?![.,]\d)(?!\s*(?:%|percent|k?wh|mwh|kw|hours?|h\b|days?))"  # a year, after a word that says so
    r"|\b[rdm]\d{1,3}\b|\bCO2\b|\bm[23]\b",  # result refs (r3, d1, m10) and units
    re.IGNORECASE,
)
NUMBER = re.compile(r"(?<![\d.,])(?:(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?|(\.\d+))(\s?%|\s?percent\b)?")


@dataclass(frozen=True)
class Cited:
    text: str
    value: float
    decimals: int
    percent: bool


def numbers_in(text: str) -> list[Cited]:
    """The figures in a text. Left out: dates, times, a year written after a word that says it is one ("in 2019",
    "February 2019"), result refs and two units (CO2, m2). Every other run of digits counts, glued to letters or not."""
    text = NOT_DATA.sub(" ", text)
    out = []
    for m in NUMBER.finditer(text):
        whole, fraction, bare, percent = m.group(1) or "0", m.group(2) or m.group(3) or "", m.group(3), m.group(4)
        value = float(whole.replace(",", "") + fraction) if not bare else float("0" + bare)
        out.append(Cited(m.group(0).strip(), value, max(0, len(fraction) - 1), percent is not None))
    return out


def leaves(obj: object, key: str = "") -> Iterator[tuple[str, object]]:
    """Every value with the name of the field holding it (list items keep their list's name)."""
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            yield from leaves(v, str(k))
    elif isinstance(obj, list | tuple):
        for v in obj:
            yield from leaves(v, key)
    else:
        yield key, obj


RELATIVE = re.compile(r"share|change|ratio|error")
"""fields holding a relative value, which a report may write as a percentage (0.12 as 12 %)"""


@dataclass(frozen=True)
class Known:
    value: float
    relative: bool


def corpus(results: Iterable[object], request: str = "") -> list[Known]:
    """Every number in the given results: numeric values, and figures inside text (a document, an error message);
    and the figures of the request itself (the site's id). Figures in text keep the percentage they were written
    with; a numeric field may be read as a percentage only if it holds a relative value."""
    out = [Known(c.value / 100 if c.percent else c.value, c.percent) for c in numbers_in(request)]
    for key, leaf in leaves(list(results)):
        if isinstance(leaf, bool) or leaf is None:
            continue
        if isinstance(leaf, int | float):
            if math.isfinite(leaf):
                out.append(Known(abs(float(leaf)), bool(RELATIVE.search(key))))
        elif isinstance(leaf, str):
            out += [Known(c.value / 100 if c.percent else c.value, c.percent) for c in numbers_in(leaf)]
    return out


def traced(cited: Cited, known: list[Known]) -> bool:
    """A plain number matches a known value as written or rounded; a percentage matches only a relative value (a
    share, a change, a ratio, or a figure written as a percentage), times 100."""
    tolerance = 0.5 * 10**-cited.decimals + 1e-9
    if cited.percent:
        return any(k.relative and abs(100 * k.value - cited.value) <= tolerance for k in known)
    return any(abs(k.value - cited.value) <= tolerance for k in known)


def _same(cited: object, actual: object) -> bool:
    """Evidence must copy the value: numbers equal (to float noise), text equal but for case and spaces."""
    if isinstance(actual, bool) or isinstance(cited, bool) or actual is None or cited is None:
        return cited == actual
    if isinstance(actual, int | float) and isinstance(cited, int | float):
        return abs(float(cited) - float(actual)) <= 1e-9 * max(1.0, abs(float(actual)))
    return str(cited).strip().casefold() == str(actual).strip().casefold()


PATH = re.compile(r"[^.\[\]]+")


def lookup(result: object, path: str) -> object:
    """The value at a path like `largest[0].hour`; raises KeyError when there is none."""
    node = result
    for part in PATH.findall(path):
        if isinstance(node, Mapping) and part in node:
            node = node[part]
        elif isinstance(node, list) and part.isdigit() and int(part) < len(node):
            node = node[int(part)]
        else:
            raise KeyError(part)
    return node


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
    refs = {e.ref for h in report.hypotheses for e in h.evidence if e.ref in results}
    known = corpus([results[r] for r in sorted(refs)] if refs else list(results.values()), request)
    cited = [c for text in report.texts() for c in numbers_in(text)]
    untraced = [c.text for c in cited if not traced(c, known)]
    if untraced:
        where = "the results this report cites as evidence" if refs else "any result"
        problems.append(
            f"these numbers are not in {where}: " + ", ".join(dict.fromkeys(untraced)) + ". Write numbers only as a "
            "result gives them (rounded, without sign, or a share as a percentage), cite the result they come from as "
            "evidence, or leave them out."
        )
    for k, h in enumerate(report.hypotheses):
        for e in h.evidence:
            if e.ref not in results:
                problems.append(f"hypothesis {k + 1}: no result with ref {e.ref!r}")
                continue
            result = results[e.ref]
            if isinstance(result, Mapping) and set(result) == {"error"} and report.status != "refuse":
                problems.append(f"hypothesis {k + 1}: {e.ref} is an error message, not evidence for a cause")
                continue
            try:
                actual = lookup(result, e.field.removeprefix("result."))
            except KeyError:
                problems.append(f"hypothesis {k + 1}: result {e.ref} has no field {e.field!r}")
                continue
            if isinstance(actual, Mapping | list):
                problems.append(f"hypothesis {k + 1}: {e.ref}.{e.field} is not a single value; name one inside it")
            elif not _same(e.value, actual):
                wrong = f"{e.ref}.{e.field} is {actual!r}, not {e.value!r}"
                problems.append(f"hypothesis {k + 1}: {wrong}; copy it exactly")
        try:
            start, end = parse_time(h.start, tz), parse_time(h.end, tz)
        except ValueError:
            problems.append(f"hypothesis {k + 1}: start and end must be YYYY-MM-DD or YYYY-MM-DDTHH:MM")
        else:
            if start and end and end < start:
                problems.append(f"hypothesis {k + 1}: end comes before start")
        if not 0 <= h.confidence <= 1:
            problems.append(f"hypothesis {k + 1}: confidence must be between 0 and 1")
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
    return Check(report, problems, cited=len(cited), traced=len(cited) - len(untraced))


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
