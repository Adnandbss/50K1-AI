"""The candidates that call a model (criteria, candidates table):

- C0: one call with the request and the site's documents, no meter data;
- C3: one call with the output of every data tool, run once on the investigated period; no tools to call;
- C4: the agent with its tools, without the documents;
- C5: the agent with its tools and the documents.

All four answer through the same `submit_report` tool and the same guardrail; the one-call candidates cite the
refs of the material they were given (d1, d2, ... for documents, m1, m2, ... for measures). They get one repair turn
like the agent, so "one call" means one call unless the first report is rejected.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

from anthropic import Anthropic

from edrift.agent import prompts
from edrift.agent.loop import AgentConfig, Outcome, investigate
from edrift.agent.report import SUBMIT_TOOL, to_answer
from edrift.agent.tools import DATA_TOOLS, Toolbox
from edrift.agent.trace import Trace
from edrift.analysis.context import read_context
from edrift.analysis.workspace import ToolError
from edrift.bench.answer import Answer
from edrift.bench.cases import Case, CaseData
from edrift.bench.cost import CostMeter

Kind = Literal["c0", "c3", "c4", "c5"]
NAMES: dict[Kind, str] = {"c0": "c0_documents", "c3": "c3_measures", "c4": "c4_agent_data", "c5": "c5_agent"}
ONE_CALL_TURNS = 2
"""the call, and one repair or reminder"""


def documents_material(data: CaseData) -> dict[str, dict[str, Any]]:
    hits = read_context(data.context, data.site.meta.local_tz).entries
    return {f"d{k + 1}": {"tool": "document", "result": hit.model_dump(mode="json")} for k, hit in enumerate(hits)}


def measures_material(data: CaseData) -> dict[str, dict[str, Any]]:
    box = Toolbox(data, documents=False)
    material: dict[str, dict[str, Any]] = {}
    for k, name in enumerate(DATA_TOOLS):
        try:
            material[f"m{k + 1}"] = {"tool": name, "result": box.run(name, {"start": "", "end": ""})}
        except ToolError as e:
            material[f"m{k + 1}"] = {"tool": name, "result": {"error": str(e)}}
    return material


def run_case(
    kind: Kind,
    case: Case,
    data: CaseData,
    client: Anthropic,
    cfg: AgentConfig,
    meter: CostMeter,
    trace_path: Path | None,
) -> tuple[Answer, Outcome]:
    tz = data.site.meta.local_tz
    results: dict[str, object] = {}
    label = f"{NAMES[kind]} {cfg.model} {cfg.effort} {case.case_id}"
    if kind in ("c4", "c5"):
        box = Toolbox(data, documents=kind == "c5")
        outcome = investigate(
            client, cfg, system=prompts.agent_system(kind == "c5"),
            tools=[s.param() for s in box.specs] + [SUBMIT_TOOL], request=prompts.agent_request(case.request.question),
            execute=box.run, results=results, tz=tz, meter=meter, trace=Trace(trace_path), label=label,
        )  # fmt: skip
    else:
        material = documents_material(data) if kind == "c0" else measures_material(data)
        results.update({ref: entry["result"] for ref, entry in material.items()})
        outcome = investigate(
            client, replace(cfg, max_turns=ONE_CALL_TURNS), system=prompts.one_call_system(kind), tools=[SUBMIT_TOOL],
            request=prompts.material_request(case.request.question, material), question=case.request.question,
            execute=None, results=results, tz=tz,
            meter=meter, trace=Trace(trace_path), label=label,
        )  # fmt: skip
    # a check passes only when the investigation ends on it; any other end leaves a failed check or none, and
    # the answer is an abstention that still counts the report's numbers for the evidence metric
    answer = to_answer(case.case_id, outcome.check, tz)
    answer = answer.model_copy(
        update={"cost_usd": outcome.usd, "latency_s": outcome.seconds, "tool_calls": outcome.tool_calls}
    )
    return answer, outcome
