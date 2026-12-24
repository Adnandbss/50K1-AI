"""Write the data of the demo page. Calls no model.

    uv run python tools/export_demo.py           write demo/src/data/ and the examples of the figure rule
    uv run python tools/export_demo.py --check   compare with what is there, write nothing

    <case>.json            one recorded investigation: question, checks, report, truth
    readings/<case>.json   the year of hourly readings it looked at
    exam.json              the 60 dev cases and what each method answered
    results.json           the scores, with their intervals

It reads the traces and answers of the last dev run (runs/) and the raw Drammen files, both on the author's machine
only. The fields allowed out are listed in edrift.bench.demo.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from edrift.bench import demo, final
from edrift.bench.cases import Case
from edrift.bench.failures import read_trace
from edrift.bench.score import score_all

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "demo" / "src" / "data"
EXAMPLES = "../../tests/figure-rule.json"
RUN = "c5_opus_medium_dev_final"
BASELINES = {"c2": "c2_gbdt", "c1": "c1_rules"}


def content() -> dict[str, str]:
    lines = (ROOT / "benchmark" / "cases" / "dev.jsonl").read_text().splitlines()
    cases = {c.case_id: c for c in map(Case.model_validate_json, lines)}
    folders = final.parts(ROOT / "runs" / "agent", RUN)
    files: dict[str, Any] = {}
    lists: dict[str, Any] = {}
    for address, case_id in demo.CASES.items():
        traces = [p for d in folders if (p := d / "traces" / f"{case_id}.jsonl").is_file()]
        if len(traces) != 1:
            sys.exit(f"{case_id}: expected one trace of {RUN}, found {len(traces)}")
        files[f"{address}.json"] = demo.investigation(cases[case_id], read_trace(traces[0]))
        lists[f"readings/{address}.json"] = demo.readings(cases[case_id])
    records = {a: files[f"{a}.json"] for a in demo.CASES}
    answers = {"c5": final.read_answers([d / "answers.jsonl" for d in folders])}
    for name, run in BASELINES.items():
        answers[name] = final.read_answers([ROOT / "runs" / f"answers_{run}_dev.jsonl"])
    scores = {n: score_all(list(cases.values()), a) for n, a in answers.items()}
    files["results.json"] = demo.results(scores, agent="c5", best_other="c2")
    lists["exam.json"] = demo.exam(cases, answers, scores)
    lists[EXAMPLES] = demo.rule_examples(records, per_case=120)
    written = {n: json.dumps(d, ensure_ascii=False, indent=1) + "\n" for n, d in files.items()}
    return written | {n: compact(d) for n, d in lists.items()}


def compact(value: Any) -> str:
    """Long lists without spaces; one line for each entry of a list."""
    text = [
        json.dumps(v, ensure_ascii=False, separators=(",", ":"))
        for v in (value if isinstance(value, list) else [value])
    ]
    return "[\n" + ",\n".join(text) + "\n]\n" if isinstance(value, list) else text[0] + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="fail if demo/src/data differs from the runs")
    check = parser.parse_args().check
    files = content()
    if check:
        differs = [n for n, t in files.items() if not (OUT / n).is_file() or (OUT / n).read_text() != t]
        sys.exit(f"differs from the runs: {', '.join(differs)}" if differs else 0)
    for name, text in files.items():
        (OUT / name).parent.mkdir(parents=True, exist_ok=True)
        (OUT / name).write_text(text)
        print(f"{name:32s} {len(text):6d} characters")


if __name__ == "__main__":
    main()
