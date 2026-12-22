"""The rules of the test run, then the runner itself on invented cases: no real case, no API call, a scratch folder."""

import importlib.util
import sys
from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType, SimpleNamespace

import anthropic
import httpx2
import pytest

from edrift.bench.answer import Answer
from edrift.bench.cost import BudgetExceeded
from edrift.bench.final import (
    FINAL,
    FinalRun,
    counted,
    not_the_case,
    parts,
    read_answers,
    refusal,
    share,
    stale_features,
)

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


def api_error(code: int, kind: str, message: str = "x") -> anthropic.APIStatusError:
    response = httpx2.Response(code, request=httpx2.Request("POST", "https://example.test"))
    return anthropic.APIStatusError(
        message, response=response, body={"type": "error", "error": {"type": kind, "message": message}}
    )


NO_CREDIT = api_error(200, "invalid_request_error", "Your credit balance is too low to access the Anthropic API.")
"""as it came once, in the middle of a stream"""


def test_errors_that_are_surely_not_the_case() -> None:
    request = httpx2.Request("POST", "https://example.test")
    assert not_the_case(NO_CREDIT) and not_the_case(BudgetExceeded("cap"))
    assert not_the_case(api_error(429, "rate_limit_error")) and not_the_case(api_error(200, "overloaded_error"))
    assert not_the_case(api_error(401, "authentication_error")) and not_the_case(api_error(404, "not_found_error"))
    assert not_the_case(anthropic.APIConnectionError(request=request)) and not_the_case(httpx2.ReadError("cut"))
    either = (api_error(400, "invalid_request_error"), api_error(500, "api_error"), api_error(200, "api_error"))
    assert not any(not_the_case(e) for e in either)
    assert not not_the_case(anthropic.APITimeoutError(request=request)) and not not_the_case(ValueError("a bug"))


def test_only_the_frozen_measures_are_accepted(tmp_path: Path) -> None:
    assert "missing" in (stale_features(tmp_path / "features.csv") or "")
    (tmp_path / "features.csv").write_text("case_id\n")
    assert "not the frozen file" in (stale_features(tmp_path / "features.csv") or "")


def load_tool(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"{name}_tool", ROOT / "tools" / f"{name}.py")
    assert spec and spec.loader
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    return tool


def fine(case_id: str) -> Answer:
    return Answer(case_id=case_id, status="refuse")


def stored(agent_runs: Path) -> dict[str, str]:
    kept = read_answers([d / "answers.jsonl" for d in parts(agent_runs, "test_c5_opus")])
    assert len({a.case_id for a in kept}) == len(kept)
    return {a.case_id: a.status for a in kept}


class Bench:
    """A test run on six invented cases with a clock that is moved by hand; `broken` maps a case to its error."""

    def __init__(self, agent_runs: Path) -> None:
        self.agent_runs, self.now = agent_runs, datetime(2026, 12, 22, tzinfo=UTC)
        self.tried: list[str] = []
        self.said: list[str] = []

    def go(self, broken: Mapping[str, Exception], part: tuple[int, int] | None = None, later: int = 31) -> bool:
        self.now += timedelta(minutes=later)
        self.tried.clear()

        def attempt(case_id: str) -> Answer:
            self.tried.append(case_id)
            if case_id in broken:
                raise broken[case_id]
            return fine(case_id)

        run = FinalRun(self.agent_runs, "test_c5_opus", part, self.said.append)
        return run.carry_out(share(CASES, "test_c5_opus", part), attempt, lambda: False, lambda: self.now)

    def counted(self, case_id: str) -> int:
        return counted(parts(self.agent_runs, "test_c5_opus"), case_id)


CASES = [f"t{k}" for k in range(6)]
REQUEST = httpx2.Request("POST", "https://example.test")
EITHER = [api_error(400, "invalid_request_error"), api_error(500, "api_error"), api_error(200, "api_error"),
          anthropic.APITimeoutError(request=REQUEST), ValueError("a bug")]  # fmt: skip


@pytest.fixture
def bench(tmp_path: Path) -> Bench:
    return Bench(tmp_path)


@pytest.mark.parametrize("error", EITHER, ids=["400", "500", "in-stream", "time-out", "bug"])
def test_a_case_that_always_fails_blocks_nothing_and_ends_as_an_abstention(bench: Bench, error: Exception) -> None:
    assert not bench.go({"t1": error}) and set(stored(bench.agent_runs)) == set(CASES) - {"t1"}
    assert bench.counted("t1") == 1
    assert not bench.go({"t1": error}) and bench.tried == ["t1"] and bench.counted("t1") == 2
    assert bench.go({"t1": error}) and stored(bench.agent_runs)["t1"] == "abstain"
    assert bench.go({}) and bench.tried == []


@pytest.mark.parametrize("error", [*EITHER, NO_CREDIT], ids=["400", "500", "in-stream", "time-out", "bug", "credit"])
def test_an_incident_stops_the_run_and_costs_no_attempt(bench: Bench, error: Exception) -> None:
    down = dict.fromkeys(CASES, error)
    for _ in range(3):
        assert not bench.go(down) and len(bench.tried) <= 2 and stored(bench.agent_runs) == {}
    assert all(bench.counted(c) == 0 for c in CASES)
    assert bench.go({}) and set(stored(bench.agent_runs).values()) == {"refuse"}


def test_two_bad_cases_side_by_side_do_not_block_the_others(bench: Bench) -> None:
    bad: dict[str, Exception] = {"t1": ValueError("a bug"), "t2": ValueError("a bug")}
    assert not bench.go(bad) and bench.tried == ["t0", "t1", "t2"]
    assert not bench.go(bad) and set(stored(bench.agent_runs)) == {"t0", "t3", "t4", "t5"}
    bench.go(bad)
    assert bench.go(bad) and stored(bench.agent_runs)["t1"] == stored(bench.agent_runs)["t2"] == "abstain"


def test_a_failed_case_waits_half_an_hour(bench: Bench) -> None:
    bench.go({"t1": ValueError("a bug")})
    assert not bench.go({}, later=10) and bench.tried == [] and "tried again after" in bench.said[-2]
    assert bench.go({}, later=21) and stored(bench.agent_runs)["t1"] == "refuse"


def test_a_failure_followed_by_an_outage_does_not_count(bench: Bench) -> None:
    assert not bench.go({"t1": ValueError("a bug"), "t2": NO_CREDIT}) and bench.counted("t1") == 0
    assert bench.go({}) and set(stored(bench.agent_runs).values()) == {"refuse"}


def test_parts_answer_each_case_once_whatever_the_cut(bench: Bench) -> None:
    assert bench.go({}, (1, 2)) and set(stored(bench.agent_runs)) == {"t0", "t2", "t4"}
    assert bench.go({}, (2, 3)) and bench.tried == ["t1"]  # cut differently by mistake: t4 is already answered
    assert bench.go({}) and bench.tried == ["t3", "t5"] and set(stored(bench.agent_runs)) == set(CASES)


def test_the_first_answer_stands_even_against_an_abstention(bench: Bench) -> None:
    one, two = (FinalRun(bench.agent_runs, "test_c5_opus", (k, 2), bench.said.append) for k in (1, 2))
    for k in range(3):
        if k == 2:
            assert two.record(fine("t0"))
        one.fail("t0", "a bug", counts=True, now=bench.now)
    assert not one.record(fine("t0")) and stored(bench.agent_runs) == {"t0": "refuse"}


def test_lines_torn_by_a_kill_lose_only_themselves(bench: Bench) -> None:
    bench.go({"t1": ValueError("a bug")})
    folder = bench.agent_runs / "test_c5_opus"
    for name in ("answers.jsonl", "failures.jsonl"):
        lines = (folder / name).read_text().splitlines()
        (folder / name).write_text("\n".join([*lines[:-1], lines[-1][:20]]))  # the last line is cut, with no line end
    assert bench.go({}) and set(stored(bench.agent_runs)) == set(CASES) and bench.tried == ["t1", "t5"]


@pytest.fixture
def runner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., int]:
    """tools/run_agent.py itself, started on the invented cases; `end` is how each investigation ends."""
    tool = load_tool("run_agent")
    cases = [SimpleNamespace(case_id=c, building="b", expected="secret_cause") for c in CASES]
    monkeypatch.setattr(tool, "ROOT", tmp_path)
    monkeypatch.setattr(tool, "load", lambda split: cases)
    monkeypatch.setattr(tool, "host", lambda building: None)
    monkeypatch.setattr(tool, "materialize", lambda case, host: None)
    monkeypatch.setattr(tool, "first_reservation", lambda *_: (1000, 1.0))
    monkeypatch.setattr(tool, "signed_in_client", lambda: None)
    meter = SimpleNamespace(spent=0.0)
    monkeypatch.setattr(tool, "CostMeter", lambda: meter)

    def run(*options: str, end: str = "report") -> int:
        def investigation(kind: str, case: SimpleNamespace, *_: object) -> tuple[Answer, SimpleNamespace]:
            meter.spent += 0.3
            return fine(case.case_id), SimpleNamespace(reason=end, usd=0.3, seconds=1.0, turns=1)

        monkeypatch.setattr(tool, "run_case", investigation)
        monkeypatch.setattr(sys, "argv", ["run_agent.py", "--candidate", "c5", *options])
        try:
            tool.main()
        except SystemExit as stop:
            return stop.code if isinstance(stop.code, int) else 2
        return 0

    return run


def test_without_a_sign_in_the_runner_stops_before_booking_a_call(monkeypatch: pytest.MonkeyPatch) -> None:
    tool = load_tool("run_agent")
    nobody = SimpleNamespace(api_key=None, auth_token=None, credentials=None)
    monkeypatch.setattr(tool.anthropic, "Anthropic", lambda **_: nobody)
    with pytest.raises(SystemExit, match="ant auth login"):
        tool.signed_in_client()


FINAL_RUN = ("--split", "test", "--final", "--run", "test_c5_opus")


def test_the_runner_stops_at_its_budget_goes_on_and_shows_no_score(
    runner: Callable[..., int], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    agent_runs = tmp_path / "runs" / "agent"
    assert runner(*FINAL_RUN, "--dry-run") == 0 and not agent_runs.exists()
    assert runner(*FINAL_RUN, "--max-usd", "1") == 1 and len(stored(agent_runs)) == 4
    assert runner(*FINAL_RUN, "--max-usd", "1") == 0 and len(stored(agent_runs)) == 6
    shown = capsys.readouterr().out
    assert "6 of 6 cases answered" in shown
    assert not any(word in shown for word in ("secret_cause", "top-1", "refuse"))


def test_a_reply_cut_before_its_end_is_not_an_answer(runner: Callable[..., int], tmp_path: Path) -> None:
    assert runner(*FINAL_RUN, "--max-usd", "9", end="truncated") == 1 and stored(tmp_path / "runs" / "agent") == {}


def test_the_runner_refuses_what_could_spoil_a_test_run(runner: Callable[..., int], tmp_path: Path) -> None:
    runner(*FINAL_RUN, "--max-usd", "9")
    for options in (("--overwrite",), ("--cases", "2"), ("--case-ids", "t1"), ("--part", "3/2"), ("--effort", "high")):
        assert runner(*FINAL_RUN, "--max-usd", "9", *options) == 2
    assert runner(*FINAL_RUN) == 2 and runner("--split", "test", "--run", "test_c5_opus", "--max-usd", "9") == 2
    for name in ("test_c5_opus", "TEST_c5_opus", "./test_c5_opus", "../agent/test_c5_opus"):
        assert runner("--run", name, "--overwrite") == 2
    assert len(stored(tmp_path / "runs" / "agent")) == 6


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
