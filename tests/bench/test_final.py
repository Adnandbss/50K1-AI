"""The rules of the test run, then the runner itself on invented cases: no real case, no API call, a scratch folder."""

import importlib.util
import json
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace

import anthropic
import httpx2
import pytest

from edrift.bench.answer import Answer
from edrift.bench.final import FINAL, answered, failures, outage, parts, refusal, share, stale_features

ROOT = Path(__file__).resolve().parents[2]
OPUS = "claude-opus-5-5"


def why(
    run: str,
    kind: str = "c5",
    model: str = OPUS,
    *,
    split: str = "test",
    effort: str = "medium",
    overwrite: bool = False,
) -> str:
    said = refusal(run, split, kind, model, effort=effort, max_tokens=32000, max_turns=12, overwrite=overwrite)
    return said or "ok"


def test_a_test_run_carries_the_name_it_is_scored_under() -> None:
    assert all(why(f"test_{name}", *made_with) == "ok" for name, made_with in FINAL.items())
    assert why("test_c5_haiku_r3", model="claude-haiku-5-5") == "ok"
    for name in ("c5_opus", "test_c5", "test_c5_gemini", "test_c5_opus_again", "test_c5_opus_r4", "test_c5_opus_3"):
        assert "name it" in why(name)
    assert "must be c5 on claude-sonnet-5-5" in why("test_c5_sonnet") and "must be c0" in why("test_c0_opus")
    assert "only C5" in why("test_c4_opus_r2", "c4")


def test_a_test_run_keeps_the_frozen_settings_and_its_answers() -> None:
    assert "frozen settings" in why("test_c5_opus", effort="high")
    assert "never discarded" in why("test_c5_opus", overwrite=True)
    assert "kept for the test split" in why("test_c5_opus", split="dev", overwrite=True)
    assert why("trial", split="dev", overwrite=True) == "ok"


def test_parts_cover_every_case_once_and_repeats_take_the_first_fifty() -> None:
    cases = list(range(150))
    split = [share(cases, "test_c5_opus", (k, 4)) for k in range(1, 5)]
    assert sorted(c for part in split for c in part) == cases
    assert share(cases, "test_c5_opus", None) == cases and share(cases, "test_c5_opus_r2", None) == cases[:50]
    assert sorted(share(cases, "test_c5_opus_r3", (1, 2)) + share(cases, "test_c5_opus_r3", (2, 2))) == cases[:50]


def test_an_outage_is_not_a_failure_of_the_case() -> None:
    request = httpx2.Request("POST", "https://example.test")

    def status(code: int, kind: str) -> anthropic.APIStatusError:
        body = {"type": "error", "error": {"type": kind, "message": "x"}}
        return anthropic.APIStatusError("x", response=httpx2.Response(code, request=request), body=body)

    assert outage(status(429, "rate_limit_error")) and outage(status(529, "overloaded_error"))
    assert outage(status(200, "overloaded_error"))  # sent in the middle of a stream
    assert outage(anthropic.APIConnectionError(request=request)) and outage(httpx2.ReadError("cut"))
    assert not outage(status(500, "api_error")) and not outage(anthropic.APITimeoutError(request=request))
    assert not outage(httpx2.ReadTimeout("slow")) and not outage(ValueError("a bug"))


def test_only_the_frozen_measures_are_accepted(tmp_path: Path) -> None:
    assert "missing" in (stale_features(tmp_path / "features.csv") or "")
    (tmp_path / "features.csv").write_text("case_id\n")
    assert "not the frozen file" in (stale_features(tmp_path / "features.csv") or "")


Play = Callable[[str], Answer]


def load_tool(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"{name}_tool", ROOT / "tools" / f"{name}.py")
    assert spec and spec.loader
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    return tool


@pytest.fixture
def runner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., int]:
    """tools/run_agent.py on six invented cases, `play` standing for the investigation. Returns the exit code."""
    tool = load_tool("run_agent")
    cases = [SimpleNamespace(case_id=f"t{k}", building="b", expected="secret_cause") for k in range(6)]
    monkeypatch.setattr(tool, "ROOT", tmp_path)
    monkeypatch.setattr(tool, "load", lambda split: cases)
    monkeypatch.setattr(tool, "host", lambda building: None)
    monkeypatch.setattr(tool, "materialize", lambda case, host: None)
    monkeypatch.setattr(tool, "CostMeter", lambda: SimpleNamespace(spent=0.0))
    monkeypatch.setattr(tool.anthropic, "Anthropic", lambda **_: None)

    def run(play: Play, *options: str) -> int:
        def investigation(kind: str, case: SimpleNamespace, *_: object) -> tuple[Answer, SimpleNamespace]:
            done = SimpleNamespace(reason="report", usd=0.1, seconds=1.0, turns=1, tool_calls=0, models=[OPUS])
            return play(case.case_id), done

        monkeypatch.setattr(tool, "run_case", investigation)
        fixed = ["--candidate", "c5", "--split", "test", "--final", "--max-usd", "1", "--run", "test_c5_opus"]
        monkeypatch.setattr(sys, "argv", ["run_agent.py", *fixed, *options])
        try:
            tool.main()
        except SystemExit as stop:
            return stop.code if isinstance(stop.code, int) else 2
        return 0

    return run


def fine(case_id: str) -> Answer:
    return Answer(case_id=case_id, status="refuse")


def stored(tmp_path: Path) -> list[Answer]:
    folders = parts(tmp_path / "runs" / "agent", "test_c5_opus")
    files = [d / "answers.jsonl" for d in folders if (d / "answers.jsonl").is_file()]
    return [Answer.model_validate_json(line) for f in files for line in f.read_text().splitlines()]


def test_parts_never_answer_a_case_twice_and_show_no_score(
    runner: Callable[..., int], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert runner(fine, "--part", "1/2") == 0 and [a.case_id for a in stored(tmp_path)] == ["t0", "t2", "t4"]
    assert runner(fine, "--part", "2/3") == 0  # cut differently by mistake: t1 and t4, and t4 is already answered
    assert runner(fine) == 0  # the rest, in one piece
    assert sorted(a.case_id for a in stored(tmp_path)) == [f"t{k}" for k in range(6)]
    shown = capsys.readouterr().out
    assert "secret_cause" not in shown and "top-1" not in shown and "refuse" not in shown
    assert runner(fine, "--overwrite") == 2 and runner(fine, "--cases", "2") == 2 and runner(fine, "--part", "3/2") == 2
    assert len(stored(tmp_path)) == 6


def test_when_two_parts_race_the_first_answer_stands(runner: Callable[..., int], tmp_path: Path) -> None:
    other = tmp_path / "runs" / "agent" / "test_c5_opus_9"
    other.mkdir(parents=True)

    def beaten(case_id: str) -> Answer:
        if case_id == "t3":
            (other / "answers.jsonl").write_text(Answer(case_id="t3", status="abstain").model_dump_json() + "\n")
        return fine(case_id)

    assert runner(beaten) == 0
    assert [a.status for a in stored(tmp_path) if a.case_id == "t3"] == ["abstain"] and len(stored(tmp_path)) == 6


def test_a_case_gets_three_attempts_and_an_outage_costs_none(runner: Callable[..., int], tmp_path: Path) -> None:
    tried: list[str] = []

    def broken(case_id: str) -> Answer:
        tried.append(case_id)
        if case_id == "t1":
            raise ValueError("a bug on this case")
        return fine(case_id)

    def down(case_id: str) -> Answer:
        raise httpx2.ConnectError("no network")

    folder = tmp_path / "runs" / "agent"
    assert runner(broken) == 1 and runner(down, "--resume") == 1
    assert failures(parts(folder, "test_c5_opus")) == {"t1": 1}
    assert runner(broken, "--resume") == 1 and "t1" not in answered(parts(folder, "test_c5_opus"))
    assert runner(broken, "--resume") == 1
    assert [a.status for a in stored(tmp_path) if a.case_id == "t1"] == ["abstain"]
    assert runner(broken, "--resume") == 0 and tried.count("t1") == 3 and len(stored(tmp_path)) == 6
    assert json.loads((folder / "test_c5_opus" / "failures.jsonl").read_text().splitlines()[0])["case_id"] == "t1"


def test_an_unfinished_run_is_left_out_unless_the_verdict_rests_on_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tool = load_tool("score_runs")
    monkeypatch.setattr(tool, "AGENT", tmp_path)
    ids = [f"t{k}" for k in range(60)]

    def write(run: str, case_ids: list[str]) -> None:
        (tmp_path / run).mkdir(exist_ok=True)
        (tmp_path / run / "answers.jsonl").write_text("".join(fine(i).model_dump_json() + "\n" for i in case_ids))

    def names() -> dict[str, str]:
        return {c: f"test_{c}" for c in FINAL}

    for run in ("test_c0_opus", "test_c5_sonnet", "test_c5_haiku", "test_c3_opus"):
        write(run, ids)
    write("test_c5_opus_1", ids[::2])
    with pytest.raises(SystemExit, match="no verdict yet: test_c5_opus has no answer for 30 of 60"):
        tool.leave_out_unfinished(ids, names(), {})
    write("test_c5_opus_2", ids[1::2])
    write("test_c4_opus", ids[:55])
    for run, n in (("test_c5_sonnet_r2", 50), ("test_c5_sonnet_r3", 50), ("test_c5_haiku_r2", 50)):
        write(run, ids[:n])
    left, again = names(), {"c5_sonnet": ["test_c5_sonnet_r2", "test_c5_sonnet_r3"], "c5_haiku": ["test_c5_haiku_r2"]}
    assert tool.leave_out_unfinished(ids, left, again) == {"c4_opus": 5, "c5_haiku repeats": 50}
    assert set(left) == set(FINAL) - {"c4_opus"} and set(again) == {"c5_sonnet"}
