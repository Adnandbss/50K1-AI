"""The project owner and a language model score the same reports; how far do they agree? (criteria, addendum 12)

    uv run python tools/judge_reports.py sheet dev --run c5_opus_medium_dev_final     the owner's scoring sheet
    uv run python tools/judge_reports.py ask dev --run c5_opus_medium_dev_final       the model's scores
    uv run python tools/judge_reports.py compare dev --run c5_opus_medium_dev_final --scores <the saved file>

On the test split (`sheet test`, `ask test`, `compare test --scores ...`) the run and the 40 reports are fixed, and
nothing works until C5 and C0 on Opus are complete.

`ask` goes through Claude Code, on the usage limits of the Claude plan it is signed in with, and stops if it is signed
in otherwise. If usage credits are turned on for the plan, calls past its limits are billed: the run stops at the first
warning that a limit is near, but only turning the credits off is sure. The first time, ask for one report (`--only 1`)
and read what Claude Code says of the call, in model.jsonl: it also holds the scores, so look at "about" alone.

`ask` shows no score; `compare` does, once the owner's are complete. Everything stays in runs/judge/ (git-ignored).
"""

from __future__ import annotations

import argparse
import fcntl
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from measure_runs import trace_of
from score_runs import ROOT, leave_out_unfinished, pct, run_answers

from edrift.bench import claude_code, final
from edrift.bench.cases import Case
from edrift.bench.judge import (
    EFFORT,
    FIRST,
    HEADLINE,
    MODEL,
    QUIET,
    RUBRIC,
    SCHEMA,
    TO_JUDGE,
    WRONG,
    Judged,
    Scores,
    agreement,
    as_text,
    exhibit,
    fingerprint,
    for_trial,
    from_model,
    objections,
    shuffled,
    system_prompt,
    to_judge,
)  # fmt: skip
from edrift.bench.score import BOOTSTRAP
from edrift.bench.sheet import scoring_sheet

TRIES = 3


def read_judged(split: str, run: str) -> list[Judged]:
    file = ROOT / "benchmark" / "cases" / f"{split}.jsonl"
    cases = [Case.model_validate_json(line) for line in file.read_text().splitlines()]
    if split == "test":
        leave_out_unfinished([c.case_id for c in cases], {c: f"test_{c}" for c in final.DECIDES_R1}, {})
    answers = {a.case_id: a for a in run_answers(run)}
    chosen = (to_judge if split == "test" else for_trial)(cases, list(answers.values()))
    judged = []
    for c in chosen:
        trace = trace_of(run, answers[c.case_id])
        assert trace is not None
        judged.append(Judged(c.case_id, c.building, exhibit(c, trace)))
    if len(judged) < (wanted := TO_JUDGE if split == "test" else FIRST + QUIET + WRONG):
        print(f"only {len(judged)} reports to score, {wanted} wanted")
    return judged


def read_lines(file: Path) -> list[dict[str, Any]]:
    """What came of each call: scores, no usable scores, or a stop. A line torn by an interruption is no line."""
    found = []
    for line in file.read_text(encoding="utf-8").splitlines() if file.is_file() else []:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and "case_id" in row:
            found.append(row)
    return found


def read_scores(file: Path) -> list[Scores]:
    """The first complete scores of each report stand."""
    first: dict[str, Scores] = {}
    for row in read_lines(file):
        if row.get("scores"):
            scores = Scores.model_validate(row)
            if scores.complete():
                first.setdefault(scores.case_id, scores)
    return list(first.values())


def ask_all(judged: list[Judged], out: Path, wanted: int) -> None:
    """Asks for what is missing, one report at a time; an interruption loses at most the reply under way."""
    with (out.parent / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("these reports are already being scored in another window")
        _ask_all(judged, out, wanted)


def _ask_all(judged: list[Judged], out: Path, wanted: int) -> None:
    scored, rows = {s.case_id for s in read_scores(out)}, read_lines(out)
    # Until one report is scored, replies without scores say nothing of the reports: the settings may be at fault.
    useless = Counter(r["case_id"] for r in rows if r.get("scores") == {} and scored)
    stops = Counter(r["case_id"] for r in rows if "stopped" in r)
    left = [j for j in judged if j.case_id not in scored and useless[j.case_id] < TRIES]
    todo = sorted(left, key=lambda j: stops[j.case_id])[:wanted]  # one that fails each time must not hold the others up
    if not todo:
        print(f"nothing to ask: {len(scored)} of {len(judged)} reports are scored")
        return
    print(f"{len(todo)} reports to score with {MODEL}, on the usage limits of your Claude plan.\nIf usage credits are "
          "turned on for it, a call past its limits is billed. This stops at the first warning; to be sure, "
          "turn them off first.")  # fmt: skip
    for k, j in enumerate(todo, 1):
        found = None
        while found is None and useless[j.case_id] < TRIES:
            try:
                claude_code.check_plan()
                reply = claude_code.ask(system_prompt(), as_text(j.exhibit), SCHEMA, MODEL, EFFORT)
            except claude_code.NotOnPlan as e:
                sys.exit(str(e))
            except claude_code.Stopped as e:
                final.append_line(out, json.dumps({"case_id": j.case_id, "stopped": str(e)}))
                sys.exit(f"stopped: {e}\nNothing is lost: the same command goes on from here.")
            found = from_model(j.case_id, reply.output)
            row = found.model_dump() if found else {"case_id": j.case_id, "scores": {}}
            final.append_line(out, json.dumps({**row, "about": reply.about}))
            useless[j.case_id] += found is None
            if reply.limit:
                sys.exit(f"stopped after report {k} of {len(todo)}: {reply.limit}.\nThe same command goes on later.")
        if found:
            scored.add(j.case_id)
        elif not scored:
            sys.exit(f"stopped: {TRIES} replies without usable scores, and no report scored so far. The fault is "
                     "probably in the settings, not in the report. The same command tries again.")  # fmt: skip
        print(f"{k} of {len(todo)}: {'scored' if found else f'no usable reply after {TRIES} tries, left unscored'}")


def compare(judged: list[Judged], split: str, mark: str, model: list[Scores], file: Path) -> None:
    if not model:
        sys.exit("the model has scored nothing yet")
    try:
        saved = json.loads(file.read_text(encoding="utf-8"))
        given_on, owner = saved["fingerprint"], [Scores.model_validate(r) for r in saved["reports"]]
    except (OSError, ValueError, KeyError, TypeError):
        sys.exit(f"{file.name} is not a file saved by the scoring sheet")
    if given_on != mark:
        sys.exit("these scores were given on another sheet: the reports or the questions have changed since")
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
        if a.kappa.draws < BOOTSTRAP:
            print(f"  its interval leaves out {pct(1 - a.kappa.draws / BOOTSTRAP)} of the resamples, where kappa has "
                  "no value")  # fmt: skip
    if split == "dev":
        print("\nA trial: too few reports to conclude on the agreement.")
    elif against := objections(lines):
        print(f"\nThe model's scores may not be quoted where the owner gave none: {'; '.join(against)}.")
    else:
        print("\nThe model's scores may be quoted where the owner gave none.")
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
    judged = read_judged(args.split, run)
    mark = fingerprint([j.exhibit for j in judged])
    judged = shuffled(judged, mark)
    folder = ROOT / "runs" / "judge" / f"{run}_{mark}"
    folder.mkdir(parents=True, exist_ok=True)
    if args.action == "sheet":
        page = folder / "sheet.html"
        page.write_text(scoring_sheet(judged, mark, f"scores_{args.split}_{mark}.json"), encoding="utf-8")
        print(f"{len(judged)} reports to score: open {page.relative_to(ROOT)}")
    elif args.action == "ask":
        ask_all(judged, folder / "model.jsonl", args.only or len(judged))
    else:
        compare(judged, args.split, mark, read_scores(folder / "model.jsonl"), args.scores)


if __name__ == "__main__":
    main()
