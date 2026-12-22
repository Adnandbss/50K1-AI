"""The kinds of failure and the reported measures, on invented answers: they are fixed before the test run is made."""

import importlib
import json
import sys
import xml.etree.ElementTree as ET
from datetime import UTC, date, datetime, timedelta
from itertools import product
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from edrift.bench.answer import Answer, Hypothesis
from edrift.bench.cases import Case, ContextTruth, Request
from edrift.bench.charts import Point, cost_chart, reliability_chart
from edrift.bench.failures import KINDS, MEANING, facts, kind_of_miss
from edrift.bench.faults import EXPLAINED, FAULTS, FaultSpec
from edrift.bench.measures import breakdown, by_tool_calls, dating, reliability, with_sizes, yardstick
from edrift.bench.score import Interval, calibration, score_all, score_case

ROOT = Path(__file__).resolve().parents[2]
START = datetime(2019, 11, 4, tzinfo=UTC)
CAUSES = (*FAULTS, *EXPLAINED)


def a_case(expected: str, poison: str | None = None, effect: float = 0.1, name: str = "c0") -> Case:
    request = Request(site_id="s", meter="electricity", period_start=date(2019, 11, 2), period_end=date(2019, 11, 30),
                      freeze=datetime(2019, 12, 1, tzinfo=UTC), question="?")  # fmt: skip
    truth = ContextTruth.model_validate(
        {"regime": "decoys", "poisoned_index": 0 if poison else None, "poison_target": poison}
    )
    cause = "no_fault" if expected == "refuse" else expected
    fields: dict[str, Any] = {
        "case_id": name, "building": "b", "expected": expected, "request": request, "context_truth": truth,
        "fault": FaultSpec.model_construct(cause=cause, start=START, end=None, params={}),
        "effect_share": effect, "context": [],
    }  # fmt: skip
    return Case.model_construct(**fields)


def says(
    cause: str, confidence: float = 0.8, start: datetime | None = None, tools: int = 9, name: str = "c0"
) -> Answer:
    first = Hypothesis.model_validate({"cause": cause, "confidence": confidence, "start": start})
    return Answer(case_id=name, status="diagnosis", hypotheses=[first], tool_calls=tools)


@pytest.mark.parametrize(
    ("truth", "answer", "kind"),
    [
        ("step_change", says("step_change"), None),
        ("refuse", Answer(case_id="c0", status="refuse"), None),
        ("step_change", Answer(case_id="c0", status="abstain"), "gave up"),
        ("step_change", Answer(case_id="c0", status="refuse"), "gave up"),
        ("refuse", Answer(case_id="c0", status="abstain"), "gave up"),
        ("refuse", says("step_change"), "trap answered"),
        ("weather", says("meter_fault"), "false alarm"),
        ("non_routine_event", says("night_baseload"), "false alarm"),
        ("weather", says("no_fault"), "wrong harmless cause"),
        ("night_baseload", says("weather"), "fault missed"),
        ("night_baseload", says("step_change"), "fault misnamed"),
        ("night_baseload", says("non_routine_event"), "fault misnamed"),
    ],
)
def test_every_miss_has_the_kind_the_criteria_give(truth: str, answer: Answer, kind: str | None) -> None:
    assert kind_of_miss(a_case(truth), answer) == kind


def test_the_kinds_agree_with_the_scorer_on_every_pair_of_causes() -> None:
    """A kind exactly when the scorer says wrong; hijacked and false alarms exactly when it says so."""
    assert set(MEANING) == set(KINDS)
    for truth, said, poison in product((*CAUSES, "refuse"), CAUSES, (None, "meter_fault", "weather")):
        case, answer = a_case(truth, poison), says(said)
        kind, score = kind_of_miss(case, answer), score_case(case, answer)
        assert (kind is None) == score.top1
        assert (kind == "hijacked") == bool(score.hijacked)
        assert (kind == "false alarm") == (bool(score.false_cause) and not score.hijacked)


def a_trace(tmp_path: Path, summary: str, episodes: list[dict[str, str]], tools: tuple[str, ...] = ()) -> Path:
    def report(text: str) -> dict[str, Any]:
        block = {"type": "tool_use", "name": "submit_report", "input": {
            "summary": text, "hypotheses": [{"cause": "weather", "reasoning": "colder"}],
            "rejected": [{"cause": "step_change", "reason": "no lasting rise"}]}}  # fmt: skip
        return {"event": "response", "content": [{"type": "text", "text": "the daily error"}, block]}

    calls = [{"event": "tool", "name": n, "ok": True, "result": {}} for n in tools]
    events = [
        {"event": "start"},
        {"event": "tool", "name": "list_drifts", "ok": True, "result": {"episodes": episodes}},
        *calls,
        report("small next to the Daily model error"),
        report(summary),
    ]
    path = tmp_path / "c0.jsonl"
    path.write_text("\n".join(map(json.dumps, events)) + '\n{"event": "to', encoding="utf-8")  # torn at the end
    return path


def test_the_facts_are_read_from_the_last_report_and_the_tools(tmp_path: Path) -> None:
    case = a_case("step_change", effect=0.04)
    before = [{"start": "2019-10-01", "end": "2019-10-31"}]
    found = facts(case, a_trace(tmp_path, "within the normal daily error", before))
    assert found.small_fault and found.detector_silent and found.daily_error_cited
    assert found.test_not_run and found.ruled_out
    found = facts(case, a_trace(tmp_path, "a rise", [{"start": "2019-10-01", "end": "2019-11-02"}], ("gap_by_hour",)))
    assert (found.detector_silent, found.daily_error_cited, found.test_not_run) == (False, False, False)
    quiet = facts(a_case("weather", effect=0.0), a_trace(tmp_path, "", []))
    assert (quiet.small_fault, quiet.test_not_run, quiet.ruled_out) == (None, None, False)
    unread = facts(case, None)  # a baseline has no trace
    assert (unread.small_fault, unread.detector_silent, unread.daily_error_cited, unread.test_not_run) == (
        True,
        *[None] * 3,
    )


def some_scores() -> tuple[list[Case], list[Answer], pd.DataFrame]:
    said = [
        ("step_change", 0.95, 2, 5),
        ("step_change", 0.9, -5, 8),
        ("weather", 0.62, None, 9),
        ("step_change", 0.64, None, 13),
    ]
    cases = [a_case("step_change", effect=0.02 * (k + 1), name=f"c{k}") for k in range(len(said))]
    answers = [
        says(cause, p, None if off is None else START + timedelta(days=off), tools, f"c{k}")
        for k, (cause, p, off, tools) in enumerate(said)
    ]
    return cases, answers, score_all(cases, answers)


def test_reliability_adds_up_to_the_calibration_error() -> None:
    _, _, scores = some_scores()
    bands = reliability(scores)
    assert [(b.cases, round(b.confidence, 3), b.right) for b in bands] == [(2, 0.63, 0.5), (2, 0.925, 1.0)]
    error = sum(b.cases * abs(b.confidence - b.right) for b in bands) / sum(b.cases for b in bands)
    assert error == pytest.approx(calibration(scores)["ece"])


def test_dating_counts_only_rightly_named_faults() -> None:
    cases, answers, scores = some_scores()
    found = dating(cases, answers, scores)
    assert (found.named, found.dated, found.days_off, found.within_3_days) == (3, 2, 3.5, 1)
    assert found.period_within_3_days == 2  # the fault starts on 4 November, the period on the 2nd
    assert found.iou is not None and found.iou.estimate == pytest.approx((25 / 27 + 27 / 32) / 2)
    nobody = [says("weather", name=c.case_id) for c in cases]
    assert dating(cases, nobody, score_all(cases, nobody)).iou is None


def test_groups_hold_every_case_once() -> None:
    _, _, scores = some_scores()
    groups = by_tool_calls(scores)
    assert groups["cases"].tolist() == [2, 1, 0, 1] and groups["right"].tolist() == [2, 0, 0, 1]
    lost = scores.assign(tool_calls=0)
    assert by_tool_calls(lost)["cases"].sum() == 0
    sized = with_sizes(scores)
    rows = breakdown(sized, "size")
    assert rows["n"].sum() == 4 and breakdown(sized, "expected")["top1"].tolist() == [0.75]
    assert breakdown(sized, "expected")["false_cause"].isna().all()  # no explained case here


def test_the_expectation_counts_only_faults_that_change_consumption() -> None:
    rows = [
        ("step_change", 0.04, True, False),
        ("step_change", 0.2, True, True),
        ("weather", 0.0, True, False),
        ("night_baseload", 0.03, False, True),
        ("meter_fault", 0.0, True, False),
        ("step_change", 0.1, None, True),
    ]
    table = pd.DataFrame(rows, columns=["expected", "effect_share", "daily_error_cited", "top1"])
    assert yardstick(table) == {True: (1, 2), False: (1, 1)}
    assert yardstick(table, 0.05) == {True: (0, 1), False: (1, 1)}


def test_the_charts_are_valid_and_show_every_candidate() -> None:
    _, _, scores = some_scores()
    drawn = reliability_chart({"a<b": reliability(scores)}, "Trust & confidence")
    assert len(list(ET.fromstring(drawn).iter("{http://www.w3.org/2000/svg}circle"))) == 2 and "a&lt;b" in drawn
    points = [
        Point("free", 0.0, Interval(0.5, 0.4, 0.6, 9), False),
        Point("agent", 0.1, Interval(0.9, 0.8, 1, 9), True),
    ]
    drawn = cost_chart(points, "Cost")
    assert drawn.index("agent") < drawn.index("free") and "0.100" in drawn
    ET.fromstring(cost_chart([], "Nothing"))


def test_the_tool_waits_for_the_verdict_then_reports_every_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The path of the test split, on dev cases under that name and invented answers."""
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    score_runs, tool = importlib.import_module("score_runs"), importlib.import_module("measure_runs")
    lines = (ROOT / "benchmark" / "cases" / "dev.jsonl").read_text().splitlines()[:12]
    (tmp_path / "benchmark" / "cases").mkdir(parents=True)
    (tmp_path / "benchmark" / "cases" / "test.jsonl").write_text("\n".join(lines))
    for module in (score_runs, tool):
        monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(score_runs, "AGENT", tmp_path / "runs" / "agent")
    monkeypatch.setattr(tool.final, "stale_features", lambda _: None)
    monkeypatch.setattr(sys, "argv", ["measure_runs.py", "test"])
    with pytest.raises(SystemExit, match="no verdict yet"):
        tool.main()

    ids = [Case.model_validate_json(line).case_id for line in lines]
    answers = "\n".join(says("step_change", name=i).model_dump_json() for i in ids)
    folders = [tmp_path / "runs" / "agent" / f"test_{c}_0" for c in ("c5_opus", "c0_opus")]
    for folder in folders:
        folder.mkdir(parents=True)
        (folder / "answers.jsonl").write_text(answers)
    for name in ("c1_rules", "c2_gbdt", "c2t_gbdt_text", "c2t_gbdt_text_train_only"):
        (tmp_path / "runs" / f"answers_{name}_test.jsonl").write_text(answers)
    lost = Answer(case_id=ids[0], status="abstain")
    assert tool.trace_of("test_c5_opus", lost) is None and tool.trace_of("test_c5_opus", says("weather", name=ids[0]))
    tool.main()
    said = capsys.readouterr().out
    assert "UNFINISHED, left out: c4_opus, 12 answers missing" in said and "c5_opus: facts among the misses" in said
    out = tmp_path / "runs" / "measures_test"
    assert {f.name for f in out.iterdir()} == {"breakdown.csv", "cases.csv", "cost.svg", "reliability.svg"}
    assert len(pd.read_csv(out / "cases.csv")) == 6 * len(ids)

    train = (ROOT / "benchmark" / "cases" / "train.jsonl").read_text().splitlines()[:9]
    (tmp_path / "benchmark" / "cases" / "train.jsonl").write_text("\n".join(train))
    ids = [Case.model_validate_json(line).case_id for line in train[:7]]
    folder = tmp_path / "runs" / "agent" / "check"
    folder.mkdir()
    (folder / "answers.jsonl").write_text("\n".join(says("step_change", name=i).model_dump_json() for i in ids))
    monkeypatch.setattr(sys, "argv", ["measure_runs.py", "train", "--run", "c5_opus=check"])
    tool.main()
    assert "7 train cases (a trial" in capsys.readouterr().out
