"""The project owner and a language model score the same reports; how far do they agree? (criteria, addendum 12)

    uv run python tools/judge_reports.py sheet dev --run c5_opus_medium_dev_final     the owner's scoring sheet
    uv run python tools/judge_reports.py ask dev --run c5_opus_medium_dev_final       the model's scores
    uv run python tools/judge_reports.py compare dev --run c5_opus_medium_dev_final --scores <the saved file>

On the test split (`sheet test`, `ask test`, `compare test --scores ...`) the run and the 40 reports are fixed, and
nothing works until C5 and C0 on Opus are complete.

`ask` goes through Claude Code, on the usage limits of the Claude plan it is signed in with, and stops if it is signed
in otherwise. If extra usage is turned on for the plan, calls past its limits are billed. It shows no score; `compare`
does, once the owner's are complete. Everything stays in runs/judge/ (git-ignored).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from measure_runs import trace_of
from score_runs import ROOT, leave_out_unfinished, pct, run_answers

from edrift.bench import claude_code, final
from edrift.bench.cases import Case
from edrift.bench.judge import (
    EFFORT,
    HEADLINE,
    MODEL,
    RUBRIC,
    SCHEMA,
    TO_JUDGE,
    TRIAL,
    Judged,
    Scores,
    agreement,
    as_text,
    exhibit,
    fingerprint,
    from_model,
    system_prompt,
    to_judge,
    trusted,
)  # fmt: skip
from edrift.bench.sheet import scoring_sheet

TRIES = 3


def read_judged(split: str, run: str, count: int) -> list[Judged]:
    file = ROOT / "benchmark" / "cases" / f"{split}.jsonl"
    cases = [Case.model_validate_json(line) for line in file.read_text().splitlines()]
    if split == "test":
        leave_out_unfinished([c.case_id for c in cases], {c: f"test_{c}" for c in final.DECIDES_R1}, {})
    answers = {a.case_id: a for a in run_answers(run)}
    judged = []
    for c in to_judge(cases, list(answers.values()), count):
        trace = trace_of(run, answers[c.case_id])
        assert trace is not None
        judged.append(Judged(c.case_id, c.building, exhibit(c, trace)))
    if len(judged) < count:
        print(f"only {len(judged)} reports with a diagnosis, {count} wanted")
    return judged


def ask_all(judged: list[Judged], out: Path, wanted: int) -> None:
    """Asks for what is missing, one report at a time; an interruption loses at most the report under way."""
    done = {s.case_id for s in read_scores(out)}
    todo = [j for j in judged if j.case_id not in done][:wanted]
    if not todo:
        print(f"nothing to ask: {len(done)} of {len(judged)} reports are scored")
        return
    try:
        plan = claude_code.check_plan()
    except claude_code.NotOnPlan as e:
        sys.exit(str(e))
    print(f"{len(todo)} reports to score with {MODEL}, on the usage limits of your Claude {plan} plan")
    for k, j in enumerate(todo, 1):
        found = None
        for _ in range(TRIES):
            try:
                output, about = claude_code.ask(system_prompt(), as_text(j.exhibit), SCHEMA, MODEL, EFFORT)
            except claude_code.Stopped as e:
                sys.exit(f"stopped: {e}\nNothing is lost: the same command goes on from here.")
            if found := from_model(j.case_id, output):
                with out.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({**found.model_dump(), "about": about}) + "\n")
                break
        print(f"{k} of {len(todo)}: {'scored' if found else f'no usable reply after {TRIES} tries, left unscored'}")


def read_scores(file: Path) -> list[Scores]:
    lines = file.read_text(encoding="utf-8").splitlines() if file.is_file() else []
    return [Scores.model_validate(json.loads(line)) for line in lines]


def compare(judged: list[Judged], mark: str, model: list[Scores], file: Path) -> None:
    saved = json.loads(file.read_text(encoding="utf-8"))
    if saved.get("fingerprint") != mark:
        sys.exit("these scores were given on another sheet: the reports or the questions have changed since")
    owner = [Scores.model_validate(r) for r in saved["reports"]]
    if {s.case_id for s in owner} != {j.case_id for j in judged} or not all(s.complete() for s in owner):
        sys.exit("the owner's scores are not complete")
    if missing := len(judged) - len(model):
        print(f"the model left {missing} of {len(judged)} reports unscored")
    lines = agreement(judged, owner, model)
    titles = {q.key: q.title for q in RUBRIC}
    print(f"{lines[0].reports} reports. Kappa: 0 is chance, 1 is full agreement. Counts are of scores 0 / 1 / 2.\n")
    for a in lines:
        kappa = "cannot be computed" if a.kappa.estimate != a.kappa.estimate else (
            f"{a.kappa.estimate:.2f} [{a.kappa.low:.2f}, {a.kappa.high:.2f}]")  # fmt: skip
        print(f"{titles[a.question]}{' (the one that counts)' if a.question == HEADLINE else ''}: kappa {kappa}, "
              f"same score {pct(a.same)}, owner {' / '.join(map(str, a.owner))}, "
              f"model {' / '.join(map(str, a.model))}")  # fmt: skip
    verdict = "may" if trusted(lines) else "may not"
    print(f"\nThe model's scores {verdict} be quoted where the owner gave none.")
    print("\nReports scored two apart on any question, with the model's reason:")
    mine, position = {s.case_id: s for s in owner}, {j.case_id: k for k, j in enumerate(judged, 1)}
    apart = [(s, key) for s in model for key in titles if abs(s.scores[key] - mine[s.case_id].scores[key]) == 2]
    for s, key in apart:
        print(f"  report {position[s.case_id]} ({s.case_id}), {titles[key]}: owner {mine[s.case_id].scores[key]}, "
              f"model {s.scores[key]}: {s.reasons[key]}")  # fmt: skip
    if not apart:
        print("  none")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["sheet", "ask", "compare"])
    parser.add_argument("split", choices=["dev", "test"])
    parser.add_argument("--run", help="dev only: the run whose reports are scored")
    parser.add_argument("--only", type=int, help="ask: stop after this many reports")
    parser.add_argument("--scores", type=Path, help="compare: the file saved by the sheet")
    args = parser.parse_args()
    if (args.split == "test") == bool(args.run):
        parser.error("--run is needed on dev, and not allowed on test")
    if (args.action == "compare") != bool(args.scores):
        parser.error("--scores goes with compare")
    if args.only is not None and (args.action != "ask" or args.only < 1):
        parser.error("--only goes with ask, and is at least 1")
    run = args.run or "test_c5_opus"
    judged = read_judged(args.split, run, TO_JUDGE if args.split == "test" else TRIAL)
    mark = fingerprint([j.exhibit for j in judged])
    folder = ROOT / "runs" / "judge" / f"{run}_{mark}"
    folder.mkdir(parents=True, exist_ok=True)
    if args.action == "sheet":
        page = folder / "sheet.html"
        page.write_text(scoring_sheet(judged, mark, f"scores_{args.split}_{mark}.json"), encoding="utf-8")
        print(f"{len(judged)} reports to score: open {page.relative_to(ROOT)}")
    elif args.action == "ask":
        ask_all(judged, folder / "model.jsonl", args.only or len(judged))
    else:
        compare(judged, mark, read_scores(folder / "model.jsonl"), args.scores)


if __name__ == "__main__":
    main()
