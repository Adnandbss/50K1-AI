"""The MCP server through a real MCP client: in process, and once as the program a host starts. No API call: the paid
tool runs against a scripted fake client."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Coroutine
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import anyio
import pytest
from anthropic import Anthropic, APIConnectionError
from anthropic.types.beta import BetaMessage

pytest.importorskip("mcp", reason="the server is an optional extra")

import httpx2
from mcp import Client, StdioServerParameters

from edrift.agent.tools import NAMES
from edrift.bench import cost as cost_module
from edrift.mcp import server as server_module
from edrift.mcp.desk import Desk, read_notes
from edrift.mcp.server import INSTRUCTIONS, PaidAgent, build

ROOT = Path(__file__).resolve().parents[2]
METER, NOTES = ROOT / "examples" / "office_meter.csv", ROOT / "examples" / "office_notes.csv"
OPEN = {"path": str(METER), "timezone": "Europe/Oslo", "country": "NO", "notes_path": str(NOTES)}
Call = Callable[..., Coroutine[Any, Any, Any]]


def talk(scenario: Callable[[Call, Client], Coroutine[Any, Any, None]], server: Any = None) -> None:
    """Run a scenario with a client; `call` returns the parsed result, or the error's text."""

    async def main() -> None:
        async with Client(server or build()) as client:

            async def call(name: str, **args: object) -> Any:
                reply = await client.call_tool(name, args)
                text = cast(Any, reply.content[0]).text
                return text if reply.is_error else json.loads(text)

            await scenario(call, client)

    anyio.run(main)


def good_report(gap: dict[str, Any], base: dict[str, Any], summary: str = "") -> dict[str, Any]:
    per_hour = gap["result"]["gap_per_hour_unoccupied"]
    return {
        "status": "diagnosis",
        "summary": summary or f"About {per_hour:.0f} kWh more is used in every idle hour since 2025-02-10.",
        "hypotheses": [
            {"cause": "night_baseload", "confidence": 0.9, "start": "2025-02-10", "end": "",
             "reasoning": "The extra load is constant and sits in idle hours.",
             "evidence": [
                 {"ref": gap["ref"], "field": "gap_per_hour_unoccupied", "value": str(per_hour)},
                 {"ref": base["ref"], "field": "unoccupied_gap_share",
                  "value": str(base["result"]["unoccupied_gap_share"])},
             ]}
        ],
        "rejected": [], "site_checks": ["Look at the mode of AHU-2."], "refusal_reason": "",
    }  # fmt: skip


def test_a_host_can_find_the_example_s_fault_and_have_its_report_checked() -> None:
    async def scenario(call: Call, client: Client) -> None:
        opened = await call("load_file", **OPEN)
        assert opened["investigated_period"] == "2025-02-10 to 2025-03-23" and opened["documents"] == 6
        assert opened["assumptions"] and opened["rows"]["missing_intervals"] == 7
        assert "night_baseload" in opened["how_to_report"] and "submit_report" not in opened["how_to_report"]
        ident = opened["investigation"]
        gap = await call("gap_by_hour", investigation=ident)
        base = await call("night_baseload", investigation=ident, start="2025-02-17", end="2025-03-16")
        assert gap["result"]["gap_per_hour_unoccupied"] == pytest.approx(18, rel=0.05)  # what the example adds
        found = await call("search_context", investigation=ident, query="manual")
        assert "AHU-2" in found["result"]["entries"][0]["text"] and found["ref"] == "r3"

        report = good_report(gap, base)
        assert (await call("check_report", investigation=ident, **report))["accepted"]
        invented = good_report(gap, base, "The fault costs 4321 kWh a week.")
        verdict = await call("check_report", investigation=ident, **invented)
        assert not verdict["accepted"] and "4321" in verdict["problems"][0]
        assert verdict["numbers_traced"] == verdict["numbers_cited"] - 1

    talk(scenario)


def test_every_tool_answers_and_gives_what_the_agent_s_tools_give() -> None:
    async def scenario(call: Call, client: Client) -> None:
        listed = (await client.list_tools()).tools
        assert [t.name for t in listed] == ["load_file", *NAMES, "check_report"]
        assert all(t.annotations and t.annotations.read_only_hint for t in listed)
        assert client.instructions == INSTRUCTIONS
        # Claude Code cuts longer ones
        assert len(INSTRUCTIONS) < 2000 and all(len(t.description or "") < 2000 for t in listed)
        await call("load_file", **OPEN)
        desk = Desk()
        desk.run("load_file", OPEN)
        for name in NAMES:
            args = {"investigation": "i1"} | ({"query": "ventilation"} if name == "search_context" else {})
            through = await call(name, **args)
            direct = desk.investigations["i1"].box.run(name, {"k": 5, **args})
            assert through["result"] == json.loads(json.dumps(direct)), name

    talk(scenario)


def test_two_files_never_mix() -> None:
    async def scenario(call: Call, client: Client) -> None:
        await call("load_file", **OPEN)
        await call("load_file", **{**OPEN, "start": "2024-12-02", "end": "2024-12-29", "notes_path": ""})
        first, second = [await call("compare_period", investigation=i) for i in ("i1", "i2")]
        assert first["ref"] == second["ref"] == "r1"
        assert first["result"]["period"] == "2025-02-10 to 2025-03-23"
        assert second["result"]["period"] == "2024-12-02 to 2024-12-29"
        assert first["result"]["gap_share"] > 0.15 > 0.03 > abs(second["result"]["gap_share"])
        assert (await call("read_context", investigation="i2"))["result"]["entries"] == []

    talk(scenario)


def test_calls_sent_together_each_get_their_own_ref() -> None:
    async def scenario(call: Call, client: Client) -> None:
        await call("load_file", **OPEN)
        refs: list[str] = []

        async def one(name: str) -> None:
            refs.append((await call(name, investigation="i1"))["ref"])

        async with anyio.create_task_group() as group:
            for name in NAMES[:-1]:
                group.start_soon(one, name)
        assert sorted(refs) == sorted(f"r{k + 1}" for k in range(len(NAMES) - 1))

    talk(scenario)


def test_what_cannot_be_answered_is_said_and_the_server_goes_on(tmp_path: Path) -> None:
    lines = METER.read_text(encoding="utf-8").splitlines(keepends=True)
    (tmp_path / "short.csv").write_text("".join(lines[:1200]), encoding="utf-8")
    (tmp_path / "words.csv").write_text("a;b\nno;numbers\n", encoding="utf-8")
    (tmp_path / "broken.xlsx").write_bytes(b"not a workbook")

    async def scenario(call: Call, client: Client) -> None:
        assert "call load_file first" in await call("compare_period", investigation="i1")
        assert "not a meter export" in await call("load_file", path="/etc/hosts", timezone="Europe/Oslo")
        assert "no file at" in await call("load_file", path=str(tmp_path / "gone.csv"), timezone="Europe/Oslo")
        assert "days of history" in await call("load_file", path=str(tmp_path / "short.csv"), timezone="Europe/Oslo")
        assert "cannot be used" in await call("load_file", path=str(tmp_path / "words.csv"), timezone="Europe/Oslo")
        said = await call("load_file", path=str(tmp_path / "broken.xlsx"), timezone="Europe/Oslo")
        assert "broken.xlsx cannot be used" in said
        assert "cannot be used" in await call("load_file", path=str(METER), timezone="Mars/Olympus")
        for wrong, said in (
            ({"meter": "steam"}, "no steam meter"),
            ({"start": "2025-02-10"}, "both start and end"),
            ({"start": "10/02/2025", "end": "2025-03-01"}, "YYYY-MM-DD"),
            ({"start": "2030-01-01", "end": "2030-02-01"}, "readings stop"),
        ):
            assert said in await call("load_file", **{**OPEN, **wrong})
        opened = await call("load_file", **{**OPEN, "country": "FR"})
        assert opened["investigation"] == "i1"  # a file that was refused opens nothing
        assert any("public-holiday" in a for a in opened["assumptions"])
        assert "'investigation' is a required property" in await call("compare_period")
        assert "Additional properties" in await call("compare_period", investigation="i1", first="x")
        assert (await call("compare_period", investigation="i1", start="2030-01-01", end="2030-01-02"))[:3] == "r1:"
        assert "no tool named" in await call("investigate", investigation="i1")  # not offered without --paid
        assert (await call("compare_period", investigation="i1"))["ref"] == "r2"

    talk(scenario)


def test_notes_are_read_or_refused_whole(tmp_path: Path) -> None:
    file = tmp_path / "notes.csv"
    file.write_text("\ufeffDate;Text\n2025-01-02T08:30;Pump; swapped\n\n", encoding="utf-8")
    note = read_notes(file, "Europe/Oslo")[0]
    assert note.date.isoformat() == "2025-01-02T07:30:00+00:00" and note.source == "note"
    for text, said in (("date,text\n02/01/2025,Pump\n", "line 2"), ("day,what\n", "columns date and text")):
        file.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match=said):
            read_notes(file, "Europe/Oslo")


# --- the paid tool ------------------------------------------------------------------------------------------------
class FakeAnthropic:
    """Calls gap_by_hour, then submits a report that cites it; `error` is raised instead, if given."""

    def __init__(self, error: Exception | None = None) -> None:
        self.beta = self.messages = self
        self.error = error
        self.requests: list[dict[str, Any]] = []

    def stream(self, **params: Any) -> Any:
        if self.error:
            raise self.error
        self.requests.append(params)
        if len(params["messages"]) == 1:
            block = {"type": "tool_use", "id": "t1", "name": "gap_by_hour", "input": {"start": "", "end": ""}}
        else:
            result = json.loads(params["messages"][-1]["content"][0]["content"])
            base = {"ref": "r1", "result": {"unoccupied_gap_share": 0}}
            report = good_report(result, base)
            del report["hypotheses"][0]["evidence"][1]
            block = {"type": "tool_use", "id": "t2", "name": "submit_report", "input": report}
        usage = {"input_tokens": 1000, "output_tokens": 100}
        body = {"id": "m", "type": "message", "role": "assistant", "model": "claude-opus-5-5", "content": [block],
                "stop_reason": "tool_use", "stop_sequence": None, "usage": usage}  # fmt: skip
        stream = SimpleNamespace(get_final_message=lambda: BetaMessage.model_validate(body))
        return _Entered(stream)


class _Entered:
    def __init__(self, stream: Any) -> None:
        self.stream = stream

    def __enter__(self) -> Any:
        return self

    def __exit__(self, *_: object) -> bool:
        return False

    def __iter__(self) -> Any:
        return iter(["start"])

    def get_final_message(self) -> BetaMessage:
        return self.stream.get_final_message()


@pytest.fixture
def ledger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "runs" / "cost_ledger.jsonl"
    monkeypatch.setattr(cost_module, "LEDGER", path)
    monkeypatch.setattr(server_module, "LEDGER", path)
    return path


def test_the_paid_agent_reports_its_cost_and_stops_at_its_limit(ledger: Path) -> None:
    fake = FakeAnthropic()

    async def scenario(call: Call, client: Client) -> None:
        tool = (await client.list_tools()).tools[-1]
        assert tool.name == "investigate" and tool.annotations and not tool.annotations.read_only_hint
        await call("load_file", **OPEN)
        await call("compare_period", investigation="i1")
        done = await call("investigate", investigation="i1")
        assert done["report"]["hypotheses"][0]["cause"] == "night_baseload" and done["usd"] > 0
        assert (await call("read_metadata", investigation="i1"))["ref"] == "r2"  # its results stay its own
        assert "its limit" in await call("investigate", investigation="i1")

    talk(scenario, build(PaidAgent(0.001, lambda: cast(Anthropic, fake))))
    assert len(fake.requests) == 2 and ledger.is_file()
    assert len(list((ledger.parent / "mcp").glob("*_i1.jsonl"))) == 1


def test_an_api_failure_is_told_to_the_host(ledger: Path) -> None:
    down = FakeAnthropic(APIConnectionError(request=httpx2.Request("POST", "https://example.test")))

    async def scenario(call: Call, client: Client) -> None:
        await call("load_file", **OPEN)
        assert "could not finish: APIConnectionError" in await call("investigate", investigation="i1")
        assert (await call("compare_period", investigation="i1"))["ref"] == "r1"

    talk(scenario, build(PaidAgent(1.0, lambda: cast(Anthropic, down))))


def test_the_program_a_host_starts() -> None:
    async def scenario(call: Call, client: Client) -> None:
        opened = await call("load_file", **OPEN)
        assert (await call("compare_period", investigation=opened["investigation"]))["result"]["days_above"] == 42

    env = {"PYTHONPATH": str(ROOT / "src")}
    talk(scenario, StdioServerParameters(command=sys.executable, args=["-m", "edrift.mcp.server"], env=env))
