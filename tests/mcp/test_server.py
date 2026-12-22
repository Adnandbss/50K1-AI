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
import numpy as np
import pandas as pd
import pytest
from anthropic import Anthropic, APIConnectionError, CredentialsError
from anthropic.types.beta import BetaMessage

pytest.importorskip("mcp", reason="the server is an optional extra")

import httpx2
from mcp import Client, StdioServerParameters

from edrift.agent.tools import DATA_TOOLS, NAMES
from edrift.bench.cost import CostMeter
from edrift.data.site import Site, SiteMeta
from edrift.mcp.desk import EXPECTED, Desk, hourly, read_notes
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


def rebuilt(tmp_path: Path, freq: str = "h", temperature: bool = True, name: str = "meter.csv") -> dict[str, str]:
    """The example's readings in another file: split into finer steps, or without the temperature."""
    table = pd.read_csv(METER, sep=";", decimal=",", skiprows=1)
    stamps = pd.to_datetime(table["Date"], format="%d.%m.%Y %H:%M")
    table.index = pd.DatetimeIndex(stamps.dt.tz_localize("Europe/Oslo", ambiguous="infer")).tz_convert("UTC")
    table = table.drop(columns="Date").resample("h").asfreq()
    parts = 4 if freq == "15min" else 1
    fine = table.loc[table.index.repeat(parts)]
    fine.index = pd.date_range(table.index[0], periods=len(fine), freq=freq)
    fine["Electricity (kWh)"] /= parts
    if not temperature:
        fine = fine.drop(columns="Outdoor temp (°C)")
    fine.dropna().to_csv(tmp_path / name, index_label="Time", date_format="%Y-%m-%dT%H:%M:%S+00:00")
    return {**OPEN, "path": str(tmp_path / name)}


def test_quarter_hours_give_the_same_figures_as_hours(tmp_path: Path) -> None:
    async def scenario(call: Call, client: Client) -> None:
        await call("load_file", **rebuilt(tmp_path))
        fine = await call("load_file", **rebuilt(tmp_path, "15min", name="fine.csv"))
        assert fine["minutes_between_readings"] == 15 and any("summed to hours" in a for a in fine["assumptions"])
        for name in DATA_TOOLS:
            one, two = [(await call(name, investigation=i))["result"] for i in ("i1", "i2")]
            for result in (one, two):
                result.pop("attributes", None)  # the file's name
            assert flat(one) == pytest.approx(flat(two), rel=0.01, abs=0.02), name

    talk(scenario)


def flat(node: Any, path: str = "") -> dict[str, float]:
    if isinstance(node, dict | list):
        items = node.items() if isinstance(node, dict) else enumerate(node)
        return {k: v for key, child in items for k, v in flat(child, f"{path}.{key}").items()}
    return {path: float(node)} if isinstance(node, int | float) else {}


def test_the_host_is_told_which_figure_allows_for_the_season() -> None:
    async def scenario(call: Call, client: Client) -> None:
        told = {t.name for t in (await client.list_tools()).tools if EXPECTED in (t.description or "")}
        opened = await call("load_file", **OPEN)
        assert EXPECTED in opened["how_to_report"]
        for name in DATA_TOOLS:  # every tool that gives a load both ways, and no other
            result = (await call(name, investigation="i1"))["result"]
            keys = {k.rsplit(".", 1)[-1] for k in flat(result)}
            both = any(k.startswith("reference_") and k.replace("reference_", "expected_", 1) in keys for k in keys)
            assert both == (name in told), name

    talk(scenario)


@pytest.mark.parametrize("zone", ["Europe/Oslo", "Asia/Kolkata", "Asia/Kathmandu", "America/St_Johns"])
def test_quarters_are_summed_by_the_clock_hour_of_the_site(zone: str) -> None:
    index = pd.date_range("2025-03-01", "2025-04-10", freq="15min", tz=zone, inclusive="left").tz_convert("UTC")
    energy = pd.DataFrame({"kWh": np.random.default_rng(4).uniform(1, 9, len(index))}, index=index)
    energy.iloc[5] = np.nan  # in the second hour
    weather = pd.DataFrame({"temp_c": 10.0}, index=index)
    meta = SiteMeta(site_id="x", source="test", local_tz=zone, primary_meters={"electricity": "kWh"})
    site = hourly(Site(meta=meta, energy=energy, weather=weather, interval=pd.Timedelta("15min")))
    assert {t.minute for t in site.local_index()} == {0} and site.local_index()[0].hour == 0
    by_hand = energy["kWh"].to_numpy().reshape(-1, 4).sum(axis=1)  # the file starts at local midnight
    assert np.isnan(by_hand[1]) and np.isfinite(by_hand).sum() == len(by_hand) - 1
    np.testing.assert_allclose(site.energy["kWh"], by_hand)


def test_without_a_temperature_the_split_by_occupancy_is_called_off(tmp_path: Path) -> None:
    async def scenario(call: Call, client: Client) -> None:
        opened = await call("load_file", **rebuilt(tmp_path, temperature=False))
        said = any("every hour counts as idle" in a for a in opened["assumptions"])
        gap = await call("gap_by_hour", investigation="i1")
        assert said == (gap["result"]["occupied_hours_per_week"] == 0) and said

    talk(scenario)


def test_the_period_and_the_meter_are_the_ones_meant(tmp_path: Path) -> None:
    lines = METER.read_text(encoding="utf-8").splitlines(keepends=True)
    (tmp_path / "4321 kWh.csv").write_text("".join(lines[:-22]), encoding="utf-8")  # stops at 01:00 on the last day

    async def scenario(call: Call, client: Client) -> None:
        opened = await call("load_file", **{**OPEN, "path": str(tmp_path / "4321 kWh.csv")})
        assert opened["data"].endswith("2025-03-23 02:00 local time")
        assert opened["investigated_period"] == "2025-02-09 to 2025-03-22"  # whole days only
        assert "4321" not in opened["question"]  # a report may repeat the question's figures
        late = {"start": "2025-03-01", "end": "2025-06-30", "meter": "electricity (KWH)"}
        clipped = await call("load_file", **{**OPEN, **late})
        assert clipped["meter"] == "electricity" and "to 2025-03-23." in clipped["question"]

    talk(scenario)


def test_notes_are_read_or_refused_whole(tmp_path: Path) -> None:
    file = tmp_path / "notes.csv"
    file.write_text('\ufeffDate;Text\n2025-01-02T08:30;"Pump; swapped"\n\n', encoding="utf-8")
    note = read_notes(file, "Europe/Oslo")[0]
    assert note.date.isoformat() == "2025-01-02T07:30:00+00:00" and note.source == "note"
    assert note.text == "Pump; swapped"
    for text, said in (
        ("date,text\n02/01/2025,Pump\n", "line 2"),
        ("day,what\n", "one column date"),
        ("date,date,text\n", "one column date"),
        ("date,text\n2025-01-02,Belt changed, unit left in manual\n", "more fields"),
        ("date,text\n2025-01-02,\n", "without a text"),
        ("date,text\n0001-01-01,Pump\n", "line 2"),
    ):
        file.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match=said):
            read_notes(file, "Europe/Oslo")


# --- the paid tool ------------------------------------------------------------------------------------------------
class FakeAnthropic:
    """Calls gap_by_hour, then submits a report that cites it; `error` is raised instead, if given."""

    def __init__(self, error: Exception | None = None) -> None:
        self.beta = self.messages = self
        self.error = error
        self.api_key: str | None = "test"
        self.auth_token: str | None = None
        self.credentials: Any = None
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


def spent(folder: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for f in folder.glob("*_ledger.jsonl") for x in f.read_text().splitlines()]


def paid(folder: Path, max_usd: float, fake: FakeAnthropic) -> Any:
    return build(PaidAgent(max_usd, lambda: cast(Anthropic, fake), folder))


def test_the_paid_agent_reports_its_cost_and_keeps_its_own_ledger(tmp_path: Path) -> None:
    fake = FakeAnthropic()
    before = CostMeter().spent, CostMeter().reserved

    async def scenario(call: Call, client: Client) -> None:
        tool = (await client.list_tools()).tools[-1]
        assert tool.name == "investigate" and tool.annotations and not tool.annotations.read_only_hint
        await call("load_file", **OPEN)
        await call("compare_period", investigation="i1")
        done = await call("investigate", investigation="i1")
        assert done["report"]["hypotheses"][0]["cause"] == "night_baseload" and done["usd"] > 0
        assert (await call("read_metadata", investigation="i1"))["ref"] == "r2"  # its results stay its own

    talk(scenario, paid(tmp_path, 1, fake))
    assert len(fake.requests) == 2 and len(list(tmp_path.glob("*_1_i1.jsonl"))) == 1
    assert [e["type"] for e in spent(tmp_path)] == ["reserve", "settle"] * 2
    assert (CostMeter().spent, CostMeter().reserved) == before


def test_the_paid_agent_stops_at_its_limit_even_in_the_middle(tmp_path: Path) -> None:
    fake = FakeAnthropic()

    async def scenario(call: Call, client: Client) -> None:
        await call("load_file", **OPEN)
        for _ in range(2):
            assert "its limit (--max-usd 0.001)" in await call("investigate", investigation="i1")

    talk(scenario, paid(tmp_path, 0.001, fake))
    assert len(fake.requests) == 1


def test_nothing_is_booked_without_a_sign_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def expired(**_: object) -> None:
        raise CredentialsError("refresh token expired")

    async def scenario(call: Call, client: Client) -> None:
        await call("load_file", **OPEN)
        assert "ant auth login" in await call("investigate", investigation="i1")

    for credentials in (None, expired):
        fake = FakeAnthropic()
        fake.api_key, fake.credentials = None, credentials
        talk(scenario, paid(tmp_path, 1, fake))
        assert spent(tmp_path) == [] and fake.requests == []


def test_an_api_failure_is_told_to_the_host(tmp_path: Path) -> None:
    down = FakeAnthropic(APIConnectionError(request=httpx2.Request("POST", "https://example.test")))

    async def scenario(call: Call, client: Client) -> None:
        await call("load_file", **OPEN)
        assert "could not finish: APIConnectionError" in await call("investigate", investigation="i1")
        assert (await call("compare_period", investigation="i1"))["ref"] == "r1"

    talk(scenario, paid(tmp_path, 1, down))


def test_the_program_a_host_starts() -> None:
    async def scenario(call: Call, client: Client) -> None:
        opened = await call("load_file", **OPEN)
        assert (await call("compare_period", investigation=opened["investigation"]))["result"]["days_above"] == 42

    env = {"PYTHONPATH": str(ROOT / "src")}
    talk(scenario, StdioServerParameters(command=sys.executable, args=["-m", "edrift.mcp.server"], env=env))
