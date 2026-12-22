"""Run an LLM candidate (C0, C3, C4 or C5) on benchmark cases, with every call metered against the hard cap.

    uv run python tools/run_agent.py --candidate c5 --model claude-haiku-5-5 --cases 5 --dry-run
    uv run python tools/run_agent.py --candidate c5 --model claude-haiku-5-5 --cases 5 --max-usd 1

--dry-run calls nothing: it builds each case's first request and prints its size and what the meter will reserve
for the first call (computed exactly as the loop computes it), to size a run before paying for it. A paid run
needs credentials (`ant auth login`, or ANTHROPIC_API_KEY); it stops before a case once this run has spent --max-usd,
and every call still goes through the ledger's 100 USD cap. The dev split is the default; the test split is for the
final evaluation (phase 4) and needs --final, --max-usd and the run name it is scored under (edrift.bench.final).

Answers go to runs/agent/<run>/answers.jsonl, one trace per case to runs/agent/<run>/traces/<case>.jsonl. A case
that fails (an API error after the SDK's retries, a bug) is written to errors.jsonl, which lists the failures of the
latest invocation only, and the run goes on. The budget cap stops it, and so does an error that would fail every case
(authentication, permission, unknown model, rejected request). The exit code is 1 if a case failed or the run
stopped on an error; reaching --max-usd is a planned stop (exit 0). An existing run is never overwritten by
accident: --resume runs only the cases it has no answer for (failed cases included), --overwrite starts it again
(refused on test). An outage (rate limit, overload, lost connection, no credit) stops the run and is not a failure.

On the test split (rules in edrift.bench.final): --part K/N takes one case in N, in the folder <run>_K; a case answered
by any part is never run again; a case that failed three times counts as an abstention; and the expected causes and the
scores are not shown while it runs. --max-usd counts what every process spends, so parallel parts share one stop.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import cast, get_args

import anthropic

from edrift.agent.loop import FALLBACKS, AgentConfig, Effort, Session
from edrift.agent.trace import Trace
from edrift.bench import final
from edrift.bench.answer import Answer
from edrift.bench.candidates.llm import NAMES, Kind, run_case, setup
from edrift.bench.cases import Case, CaseData, Host, host, materialize
from edrift.bench.cost import BudgetExceeded, CostMeter, price_of, worst_case
from edrift.bench.score import score_all, summary

ROOT = Path(__file__).resolve().parents[1]


def load(split: str) -> list[Case]:
    lines = (ROOT / "benchmark" / "cases" / f"{split}.jsonl").read_text().splitlines()
    return [Case.model_validate_json(line) for line in lines]


def first_reservation(kind: Kind, case: Case, data: CaseData, cfg: AgentConfig) -> tuple[int, float]:
    """The input estimate and the reservation of a case's first call, computed exactly as the loop computes them."""
    s = setup(kind, case, data, cfg)
    session = Session(cast(anthropic.Anthropic, None), s.cfg, s.system, s.tools, cast(CostMeter, None), Trace(None), "")
    session.add_user(s.request)
    tokens = session.input_estimate()
    return tokens, worst_case(s.cfg.model, tokens, s.cfg.max_tokens, session.fallbacks)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--candidate", choices=list(NAMES), required=True)
    parser.add_argument("--model", default="claude-opus-5-5")
    parser.add_argument("--effort", default="medium", choices=list(get_args(Effort)))
    parser.add_argument("--split", default="dev", choices=["train", "dev", "test"])
    parser.add_argument("--final", action="store_true", help="required to run on the test split (phase 4)")
    parser.add_argument("--cases", type=int, default=None, help="the first N cases of the split")
    parser.add_argument("--case-ids", nargs="*", default=None)
    parser.add_argument("--max-usd", type=float, default=None,
                        help="stop before a case once this run spent this (default 1; required on test)")  # fmt: skip
    parser.add_argument("--max-tokens", type=int, default=32000)
    parser.add_argument("--max-turns", type=int, default=12)
    parser.add_argument("--run", default=None, help="run name (default: candidate_model_effort_split)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true", help="run only the cases this run has no answer for")
    parser.add_argument("--overwrite", action="store_true", help="discard this run's answers and start again")
    parser.add_argument("--part", default=None, metavar="K/N", help="test only: one case in N, from the K-th")
    args = parser.parse_args()
    if args.resume and args.overwrite:
        sys.exit("--resume and --overwrite contradict each other: choose one")
    if args.split == "test" and not args.final:
        sys.exit("the test split is for the final evaluation (phase 4): add --final to run on it")
    kind = cast(Kind, args.candidate)
    price_of(args.model)  # refuse an unpriced model before anything else
    cfg = AgentConfig(model=args.model, effort=args.effort, max_tokens=args.max_tokens, max_turns=args.max_turns)
    cases = load(args.split)
    final_run = args.split == "test"
    if final_run and (args.case_ids is not None or args.cases is not None):
        sys.exit("a run on the test split takes its cases by rule: use --part K/N to split it")
    if args.part is not None and not final_run:
        sys.exit("--part is for the test split")
    if args.case_ids is not None:
        if not args.case_ids:
            sys.exit("--case-ids needs at least one case id")
        unknown = set(args.case_ids) - {c.case_id for c in cases}
        if unknown:
            sys.exit(f"no such case in the {args.split} split: {', '.join(sorted(unknown))}")
        cases = [c for c in cases if c.case_id in set(args.case_ids)]
    if args.cases is not None:
        if args.cases < 1:
            sys.exit("--cases must be at least 1")
        cases = cases[: args.cases]
    run = args.run or f"{NAMES[kind]}_{args.model}_{args.effort}_{args.split}"
    why = final.refusal(run, args.split, kind, args.model, effort=args.effort, max_tokens=args.max_tokens,
                        max_turns=args.max_turns, overwrite=args.overwrite)  # fmt: skip
    if why:
        sys.exit(why)
    if final_run and args.max_usd is None and not args.dry_run:
        sys.exit("a run on the test split needs its budget: --max-usd")
    part = None
    if args.part is not None:
        match = re.fullmatch(r"([1-9]\d*)/([1-9]\d*)", args.part)
        if match is None or int(match[1]) > int(match[2]):
            sys.exit("--part is K/N, with K from 1 to N")
        part = (int(match[1]), int(match[2]))
    if final_run:
        cases = final.share(cases, run, part)
    max_usd = 1.0 if args.max_usd is None else args.max_usd
    out = ROOT / "runs" / "agent" / (f"{run}_{part[0]}" if part else run)
    hosts: dict[str, Host] = {}

    if args.dry_run:
        fallbacks = FALLBACKS.get(args.model, ())
        for case in cases:
            data = materialize(case, hosts.setdefault(case.building, host(case.building)))
            tokens, reserved = first_reservation(kind, case, data, cfg)
            print(f"{case.case_id} {case.expected:20s} first request ~{tokens:,} tokens; the meter reserves "
                  f"{reserved:.3f} USD for this call (worst case, {1 + len(fallbacks)} model(s))")  # fmt: skip
        return

    answers_file, errors_file, failures_file = (out / f"{n}.jsonl" for n in ("answers", "errors", "failures"))
    answered: set[str] = set()
    if answers_file.is_file() and answers_file.read_text().strip():
        if args.overwrite:
            answers_file.write_text("", encoding="utf-8")
        elif args.resume:
            kept = []
            for line in answers_file.read_text().splitlines():
                try:
                    kept.append(Answer.model_validate_json(line))
                except ValueError:  # a line torn by an interruption: its case is run again
                    continue
            whole = answers_file.with_suffix(".tmp")  # written aside, then swapped: a kill here loses nothing
            whole.write_text("".join(a.model_dump_json() + "\n" for a in kept), encoding="utf-8")
            whole.replace(answers_file)
            answered = {a.case_id for a in kept}
        else:
            sys.exit(f"run {run} already has answers: add --resume to finish it, or --overwrite to start again")
    if errors_file.is_file():
        errors_file.unlink()  # it lists this invocation's failures; a failed case has no answer and is run again
    cases = [c for c in cases if c.case_id not in answered]
    client = anthropic.Anthropic(max_retries=4)
    meter = CostMeter()
    out.mkdir(parents=True, exist_ok=True)
    spent_before = meter.spent
    answers, outcomes, done = [], [], []
    stopped, failed = False, 0

    def siblings() -> list[Path]:
        return final.parts(out.parent, run)

    def given_up(case_id: str) -> bool:
        """On test: a case that failed three times is recorded as an abstention, and not run again."""
        if final.failures(siblings()).get(case_id, 0) < final.ATTEMPTS:
            return False
        with answers_file.open("a", encoding="utf-8") as f:
            f.write(Answer(case_id=case_id, status="abstain").model_dump_json() + "\n")
        print(f"{case_id} failed {final.ATTEMPTS} times: it counts as an abstention")
        return True

    for case in cases:
        if meter.spent - spent_before >= max_usd:
            print(f"stopping: this run spent {meter.spent - spent_before:.3f} USD (--max-usd {max_usd})")
            break
        if final_run and (case.case_id in final.answered(siblings()) or given_up(case.case_id)):
            continue
        data = materialize(case, hosts.setdefault(case.building, host(case.building)))
        try:
            answer, outcome = run_case(kind, case, data, client, cfg, meter, out / "traces" / f"{case.case_id}.jsonl")
        except BudgetExceeded as e:
            print(f"stopping: {e}")
            stopped = True
            break
        except (
            anthropic.AuthenticationError,
            anthropic.PermissionDeniedError,
            anthropic.NotFoundError,
            anthropic.BadRequestError,
        ) as e:  # a missing credential, an unknown model, a rejected header or schema: every case would fail alike
            print(f"stopping: {type(e).__name__}: {e}")
            stopped = True
            break
        except Exception as e:  # recorded, and rerun by --resume
            if final.outage(e):
                print(f"stopping at {case.case_id}, not counted as a failure: {type(e).__name__}: {e}")
                stopped = True
                break
            failure = json.dumps({"case_id": case.case_id, "error": f"{type(e).__name__}: {e}"}) + "\n"
            for file in (errors_file, failures_file):
                with file.open("a", encoding="utf-8") as f:
                    f.write(failure)
            print(f"{case.case_id} failed: {type(e).__name__}: {e}")
            failed += 1
            if final_run:
                given_up(case.case_id)
            continue
        if final_run and case.case_id in final.answered(siblings()):
            print(f"{case.case_id}: another part answered it meanwhile; the first answer stands")
            continue
        answers.append(answer)
        outcomes.append(outcome)
        done.append(case)
        with answers_file.open("a", encoding="utf-8") as f:
            f.write(answer.model_dump_json() + "\n")
        verdict = "" if final_run else f"expected {case.expected:19s} got {answer.top or answer.status:19s} "
        print(f"{case.case_id} {verdict}({outcome.reason}) "
              f"{outcome.usd:.4f} USD {outcome.seconds:.0f} s, {outcome.turns} turns, {outcome.tool_calls} tools, "
              f"numbers {answer.numbers_traced}/{answer.numbers_cited}")  # fmt: skip
    if not done:
        sys.exit(1 if stopped or failed else 0)
    costs = [o.usd for o in outcomes]
    ends = dict(Counter(o.reason for o in outcomes))
    models = dict(Counter(m for o in outcomes for m in o.models))
    print(f"\n{len(done)} cases: {sum(costs):.3f} USD in all, {statistics.mean(costs):.4f} per case "
          f"(max {max(costs):.4f}), median {statistics.median(o.seconds for o in outcomes):.0f} s; "
          f"ends: {ends}; models: {models}")  # fmt: skip
    print(f"at this rate, 150 cases would cost about {150 * statistics.mean(costs):.2f} USD")
    if not final_run:
        s = summary(score_all(done, answers))
        print(f"top-1 {s['top1'][0]:.0%} on {len(done)} cases (scores are compared by tools/score_runs.py)")  # type: ignore[index]
    if stopped or failed:
        print(
            "; ".join(
                ([f"{failed} case(s) failed (errors.jsonl)"] if failed else [])
                + (["the run stopped early"] if stopped else [])
            )
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
