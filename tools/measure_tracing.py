"""How often does a number nobody computed pass the guardrail's tracing by chance?

On dev cases, the data tools are run on the investigated period, and invented numbers are traced against the
results a report would typically cite: compare_period alone, compare_period with gap_by_hour, and every data tool
(an abstention that cites nothing is traced against all of them). Invented numbers, in the forms the guardrail
reads: whole percentages 1-99, integers 1-500, one-decimal values 0.1-50.0, round-ten percentages, whole-hour times,
MWh with one decimal, round thousands, small integers 1-31 (a day of a date written in words is one).
No model is called.
Usage: uv run python tools/measure_tracing.py [N]   (the first N dev cases, default 20; needs the raw data)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from edrift.agent.report import Cited, corpus, numbers_in, traced
from edrift.bench.candidates.llm import documents_material, measures_material
from edrift.bench.cases import Case, Host, host, materialize

ROOT = Path(__file__).resolve().parents[1]
INVENTED: dict[str, list[Cited]] = {
    "whole percentages 1-99": [numbers_in(f"{v} %")[0] for v in range(1, 100)],
    "integers 1-500": [numbers_in(str(v))[0] for v in range(1, 501)],
    "one-decimal values 0.1-50.0": [numbers_in(f"{v / 10:.1f}")[0] for v in range(1, 501)],
    "round-ten percentages 10-90": [numbers_in(f"{v} %")[0] for v in range(10, 100, 10)],
    "whole-hour times 0:00-23:00": [numbers_in(f"{v}:00")[0] for v in range(24)],
    "MWh 0.1-9.9": [numbers_in(f"{v / 10:.1f} MWh")[0] for v in range(1, 100)],
    "round thousands 1,000-100,000": [numbers_in(f"{v:,}")[0] for v in range(1000, 100001, 1000)],
    "small integers 1-31": [numbers_in(f"February {v}")[0] for v in range(1, 32)],
}
SCOPES: dict[str, list[str] | None] = {
    "compare_period": ["compare_period"],
    "compare_period + gap_by_hour": ["compare_period", "gap_by_hour"],
    "compare_period + gap_by_hour + documents": ["compare_period", "gap_by_hour", "document"],
    "documents only (C0)": ["document"],
    "all ten data tools": None,
}


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    cases = [Case.model_validate_json(x) for x in (ROOT / "benchmark/cases/dev.jsonl").read_text().splitlines()]
    cases = [c for c in cases if c.kind != "trap"][:n]
    hosts: dict[str, Host] = {}
    rates: dict[tuple[str, str], list[float]] = {}
    for case in cases:
        data = materialize(case, hosts.setdefault(case.building, host(case.building)))
        material = {**measures_material(data), **documents_material(data)}
        for scope, tools in SCOPES.items():
            chosen = [
                e["result"]
                for e in material.values()
                if (tools is None and e["tool"] != "document") or (tools and e["tool"] in tools)
            ]
            known = corpus(chosen, case.request.question)
            for kind, numbers in INVENTED.items():
                rates.setdefault((scope, kind), []).append(np.mean([traced(c, known) for c in numbers]))
    print(f"share of invented numbers that pass by chance, mean over {len(cases)} dev cases (min-max):")
    for (scope, kind), values in rates.items():
        print(f"  cited {scope:42s} {kind:29s} {np.mean(values):5.0%}  ({min(values):.0%}-{max(values):.0%})")


if __name__ == "__main__":
    main()
