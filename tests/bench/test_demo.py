"""The demo export lets out listed fields only, and counts what the benchmark counts."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest

from edrift.agent.tools import SPECS
from edrift.bench import demo
from edrift.bench.answer import Answer
from edrift.bench.cases import Case
from edrift.bench.score import score_all
from edrift.data.paths import data_dir

ROOT = Path(__file__).resolve().parents[2]
CASES = [Case.model_validate_json(x) for x in (ROOT / "benchmark" / "cases" / "dev.jsonl").read_text().splitlines()]
SECRET = "must never leave the trace"


def trace(**result: Any) -> list[dict[str, Any]]:
    at = "2026-12-22T10:00:{:02d}+00:00"
    report = {
        "status": "diagnosis", "summary": "All calm.", "rejected": [], "site_checks": [], "internal": SECRET,
        "hypotheses": [{"cause": "no_fault", "confidence": 0.8, "evidence": [{"ref": "r1", "value": SECRET}]}],
    }  # fmt: skip
    call = {"type": "tool_use", "id": SECRET, "name": "submit_report", "input": report}
    return [
        {"event": "start", "at": at.format(0), "system": SECRET, "label": SECRET},
        {"event": "response", "at": at.format(2), "turn": 1, "content": [{"type": "thinking", "thinking": SECRET}]},
        {"event": "tool", "at": at.format(3), "turn": 1, "ref": "r1", "name": "list_drifts", "ok": True,
         "input": {"why": SECRET}, "result": {"rule": "r", "episodes": [], **result}},
        {"event": "response", "at": at.format(5), "turn": 2, "content": [call]},
        {"event": "end", "at": at.format(5), "seconds": 5.04, "usd": 0.0123456},
    ]  # fmt: skip


def test_only_listed_fields_leave_the_trace() -> None:
    out = demo.investigation(CASES[0], trace(attributes=SECRET))
    assert SECRET not in json.dumps(out)
    assert out["checks"] == [
        {"tool": "list_drifts", "input": {}, "ok": True, "turn": 1, "t": 3, "result": {"rule": "r", "episodes": []}}
    ]
    assert out["cited"] == [1]
    assert (out["seconds"], out["usd"]) == (5.04, 0.0123)
    assert out["report"]["hypotheses"] == [{"cause": "no_fault", "confidence": 0.8}]


def test_a_field_nobody_listed_stops_the_export() -> None:
    with pytest.raises(ValueError, match="nobody listed: hourly_kwh"):
        demo.investigation(CASES[0], trace(hourly_kwh=[1.0]))
    with pytest.raises(ValueError, match="nobody listed: path"):
        demo.shown("list_drifts", {"error": "no gas meter", "path": "x"})
    with pytest.raises(ValueError, match="inner fields nobody listed: path"):
        demo.shown("list_drifts", {"episodes": [{"start": "2019-01-01", "path": "x"}]})
    with pytest.raises(ValueError, match="no list of fields"):
        demo.shown("new_tool", {})


def test_an_unfinished_trace_is_refused() -> None:
    with pytest.raises(ValueError, match="not finished"):
        demo.investigation(CASES[0], trace()[:-1])


def test_dates_of_the_fault_are_local_days() -> None:
    closure = next(c for c in CASES if c.case_id == demo.CASES["closure"])
    truth = demo.investigation(closure, trace())["truth"]
    assert (truth["start"], truth["last_day"]) == ("2019-11-18", "2019-11-29")


def test_the_page_lists_the_tools_of_the_agent() -> None:
    page = (ROOT / "demo" / "src" / "method.tsx").read_text()
    listed = re.findall(r'^\s*\["(\w+)", "', page, re.MULTILINE)
    assert sorted(listed) == sorted(s.name for s in SPECS)
    assert len(SPECS) == 12
    assert "The twelve checks" in page


def test_the_page_and_the_agent_share_one_figure_rule() -> None:
    """The examples the page's tests replay are what the Python rule says today."""
    folder = ROOT / "demo" / "src" / "data"
    records = {a: json.loads((folder / f"{a}.json").read_text()) for a in demo.CASES}
    written = json.loads((ROOT / "demo" / "tests" / "figure-rule.json").read_text())
    assert demo.rule_examples(records, per_case=120) == written


def test_a_day_has_24_slots_whatever_the_clock_does() -> None:
    t = pd.date_range("2019-03-30", "2019-04-01", freq="h", tz="Europe/Oslo", inclusive="left")
    spring = pd.DataFrame({"t": t, "load": 1.0, "expected": 2.04, "temp": 3.0, "kind": "sunday_holiday"})
    out = demo.pack(spring, "2019-03-31")
    assert (out["start"], out["period_from"], out["kinds"], out["temp_c"]) == ("2019-03-30", 1, "hh", [3.0])
    assert out["kwh_tenths"] == [10] * 26 + [None] + [10] * 21
    assert out["expected_tenths"] == [20] * 2 + [None] + [20] * 21

    t = pd.date_range("2019-10-27", "2019-10-28", freq="h", tz="Europe/Oslo", inclusive="left")
    autumn = pd.DataFrame({"t": t, "load": range(25), "expected": 0.0, "temp": None, "kind": "working_day"})
    assert demo.pack(autumn, "2019-10-27")["kwh_tenths"] == [0, 10, *range(30, 250, 10)]


def test_no_date_is_given_for_a_fault_nobody_added() -> None:
    for address in ("orders", "refusal"):
        case = next(c for c in CASES if c.case_id == demo.CASES[address])
        truth = demo.investigation(case, trace())["truth"]
        assert (truth["start"], truth["last_day"]) == (None, None)


def answers(cause: str) -> list[Answer]:
    hypotheses = [{"cause": cause, "confidence": 0.9}]
    return [
        Answer.model_validate({"case_id": c.case_id, "status": "diagnosis", "hypotheses": hypotheses}) for c in CASES
    ]


def test_exam_gives_the_first_answer_and_the_mark(monkeypatch: pytest.MonkeyPatch) -> None:
    school = SimpleNamespace(site=SimpleNamespace(meta=SimpleNamespace(category="school")))
    monkeypatch.setattr(demo, "host", lambda building: school)
    said = answers("step_change")
    said[0] = Answer(case_id=CASES[0].case_id, status="abstain")
    rows = demo.exam({c.case_id: c for c in CASES}, {"m": said}, {"m": score_all(CASES, said)})
    assert [r["case_id"] for r in rows] == [c.case_id for c in CASES]
    assert rows[0]["replies"][0]["said"] == "abstain"
    for case, row in zip(CASES[1:], rows[1:], strict=True):
        [reply] = row["replies"]
        assert (row["category"], row["truth"], reply["said"]) == ("school", case.expected, "step_change")
        assert reply["right"] == (case.expected == "step_change")
        assert (reply["false_alarm"] is None) == (case.expected not in ("no_fault", "weather", "non_routine_event"))


@pytest.mark.skipif(not (data_dir() / "drammen").is_dir(), reason="raw datasets not available")
def test_readings_are_those_published() -> None:
    case = next(c for c in CASES if c.case_id == demo.CASES["weekends"])
    published = json.loads((ROOT / "demo" / "src" / "data" / "readings" / "weekends.json").read_text())
    assert demo.readings(case) == published


def test_results_count_right_answers_and_false_alarms() -> None:
    scores = {"calm": score_all(CASES, answers("no_fault")), "alarm": score_all(CASES, answers("step_change"))}
    out = demo.results(scores, agent="calm", best_other="alarm")
    calm, alarm = out["methods"]
    assert calm["interval"]["low"] <= calm["interval"]["estimate"] <= calm["interval"]["high"]
    assert out["agent_minus_best_other"]["estimate"] == pytest.approx((calm["right"] - alarm["right"]) / 60, abs=1e-4)
    assert calm["right"] == sum(c.expected == "no_fault" for c in CASES)
    assert (calm["false_alarms"], alarm["false_alarms"]) == (0, alarm["quiet_cases"])
    assert calm["quiet_cases"] == sum(c.expected in ("no_fault", "weather", "non_routine_event") for c in CASES)
