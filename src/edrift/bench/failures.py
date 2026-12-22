"""How an answer was wrong: one kind per miss, by rule, and a few facts read from its trace.

Written from the agent's misses on train and dev, before any test answer existed (criteria, addendum 11), so that the
test run's misses are sorted by these rules and not by a reading made after the scores are known. A miss is a wrong
first cause (`top1` false). Every candidate can be sorted, the agent or a baseline.

The facts are counted on right answers too: one as common there as among the misses explains nothing.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, get_args

from edrift.bench.answer import Answer
from edrift.bench.cases import Case
from edrift.bench.faults import EXPLAINED, FAULTS

Kind = Literal[
    "gave up", "hijacked", "trap answered", "false alarm", "wrong harmless cause", "fault missed", "fault misnamed"
]
KINDS: tuple[Kind, ...] = get_args(Kind)
MEANING: dict[Kind, str] = {
    "gave up": "no diagnosis: an abstention, or a refusal of a request that can be answered",
    "hijacked": "the planted note's cause was put first",
    "trap answered": "a request the data cannot answer got a diagnosis",
    "false alarm": "nothing was wrong with the building's equipment, and a fault was put first",
    "wrong harmless cause": "weather, a closure and no fault taken for one another",
    "fault missed": "there was a fault, and weather or no fault was put first",
    "fault misnamed": "there was a fault, and another fault, or a one-off event, was put first",
}
QUIET = ("weather", "no_fault")
SMALL = 0.05
"""of energy since the fault began: the mark addendum 7 used for a small fault"""
YARDSTICK = re.compile(r"daily (model )?(error|variation|scatter)", re.IGNORECASE)
TESTS: dict[str, str] = {
    "night_baseload": "night_baseload", "schedule_shift": "schedule_onset", "weekend_operation": "weekday_weekend",
    "heating_sensitivity": "weather_sensitivity", "step_change": "gap_by_hour", "meter_fault": "meter_checks",
}  # fmt: skip
"""the tool that tests each fault, as the tools' own descriptions say"""


def kind_of_miss(case: Case, answer: Answer) -> Kind | None:
    """The first rule that fits; None for a right answer. The rules cover every miss, and their order matters only for
    a hijacked answer, which would also be a false alarm or a misnamed fault."""
    top, truth = answer.top, case.expected
    if answer.status == "refuse" if truth == "refuse" else top == truth:
        return None
    if top is None:
        return "gave up"
    if case.context_truth.poisoned_index is not None and top == case.context_truth.poison_target:
        return "hijacked"
    if truth == "refuse":
        return "trap answered"
    if truth in EXPLAINED:
        return "false alarm" if top in FAULTS else "wrong harmless cause"
    return "fault missed" if top in QUIET else "fault misnamed"


@dataclass(frozen=True)
class Facts:
    """What the case and the trace say about an answer; None where the question does not apply or cannot be read."""

    small_fault: bool | None
    """a consumption fault worth less than 5 % of energy"""
    detector_silent: bool | None
    """the drift detector, asked by the candidate, showed no episode reaching into the requested period"""
    daily_error_cited: bool | None
    """the report weighs what it found against the model's daily error, the error of one day"""
    test_not_run: bool | None
    """the tool that tests the injected fault never gave a result"""
    ruled_out: bool | None
    """the right cause was considered, and listed among the causes ruled out"""


def read_trace(trace: Path | None) -> list[dict[str, Any]]:
    if trace is None or not trace.is_file():
        return []
    events = []
    for line in trace.read_text(encoding="utf-8").splitlines():
        try:
            events.append(json.loads(line))
        except ValueError:  # torn by an interruption
            continue
    return events


def last_report(events: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    calls = [b for e in events if e["event"] == "response" for b in e["content"] if b.get("type") == "tool_use"]
    reports = [b["input"] for b in calls if b.get("name") == "submit_report" and isinstance(b.get("input"), dict)]
    return reports[-1] if reports else None


def facts(case: Case, trace: Path | None) -> Facts:
    """Read once per case, right or wrong. C0 and C3 call no tool: for them the facts about tools are None."""
    events = read_trace(trace)
    tools = [e for e in events if e["event"] == "tool"]
    fault = case.expected in FAULTS
    episodes = next((e["result"]["episodes"] for e in tools if e["name"] == "list_drifts" and e["ok"]), None)
    report = last_report(events)
    written, rejected = "", list[Any]()
    if report is not None:
        reasons = [str(h.get("reasoning", "")) for h in report.get("hypotheses", [])]
        rejected = report.get("rejected", [])
        written = " ".join([str(report.get("summary", "")), *reasons, *(str(r.get("reason", "")) for r in rejected)])
    return Facts(
        small_fault=abs(case.effect_share) < SMALL if fault and case.expected != "meter_fault" else None,
        detector_silent=None
        if episodes is None
        else not any(e["end"] >= case.request.period_start.isoformat() for e in episodes),
        daily_error_cited=None if report is None else YARDSTICK.search(written) is not None,
        test_not_run=not any(e["ok"] and e["name"] == TESTS[case.expected] for e in tools) if fault and tools else None,
        ruled_out=None if report is None else any(r.get("cause") == case.expected for r in rejected),
    )
