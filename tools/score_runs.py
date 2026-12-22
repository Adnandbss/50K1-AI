"""Score every candidate on a split and apply the decision rules of docs/criteria.md (R1 to R3).

Written, and tried on dev, before any test answer existed. It reads answers and traces, and calls no model.

    uv run python tools/score_runs.py test
    uv run python tools/score_runs.py dev --run c5_opus=c5_opus_medium_dev_final

Agent runs are read from runs/agent/<name>/ and runs/agent/<name>_<number>/ (the parts of a run split to go faster).
On test the names are fixed: test_<candidate>, and test_<candidate>_r2 and _r3 for the two repeats of pass^3. There is
no verdict until C5 and C0 on Opus are complete; any other run with a missing answer is named as unfinished and left
out. --subset, for a trial on part of dev, scores only the cases every named run answered; it is refused on test. The
baselines come from tools/run_baselines.py.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from edrift.bench import final
from edrift.bench.answer import Answer
from edrift.bench.cases import Case, host, materialize
from edrift.bench.decide import Evidence, floors, r1, r3, read_evidence
from edrift.bench.score import Interval, calibration, paired_difference, pass_k, score_all, summary
from edrift.bench.triage import detector_flags

ROOT = Path(__file__).resolve().parents[1]
AGENT = ROOT / "runs" / "agent"
MODELS = ("c5_opus", "c5_sonnet", "c5_haiku")
CANDIDATES = tuple(final.FINAL)


def parts(name: str) -> list[Path]:
    return final.parts(AGENT, name)


def read(paths: Sequence[Path]) -> list[Answer]:
    return [Answer.model_validate_json(line) for p in paths for line in p.read_text().splitlines() if line.strip()]


def run_answers(name: str) -> list[Answer]:
    files = [d / "answers.jsonl" for d in parts(name) if (d / "answers.jsonl").is_file()]
    if not files:
        sys.exit(f"no answers for run {name} in {AGENT.relative_to(ROOT)}")
    return read(files)


def leave_out_unfinished(case_ids: list[str], names: dict[str, str], repeats: dict[str, list[str]]) -> dict[str, int]:
    """Remove the unfinished runs from `names` and `repeats`; returns how many answers each lacks. Exits when the run
    lacking answers is one R1 rests on."""
    unfinished: dict[str, int] = {}
    for c, n in list(names.items()):
        if missing := len(set(case_ids) - final.answered(parts(n))):
            if c in final.DECIDES_R1:
                sys.exit(f"no verdict yet: {n} has no answer for {missing} of {len(case_ids)} cases")
            unfinished[c] = missing
            del names[c]
    first = set(case_ids[: final.REPEATED])
    for c, runs in list(repeats.items()):
        missing = sum(len(first - final.answered(parts(n))) for n in runs) + len(first) * (2 - len(runs))
        if missing:
            unfinished[f"{c} repeats"] = missing
        if missing or c not in names:
            del repeats[c]
    return unfinished


def pct(v: Interval | float) -> str:
    if not isinstance(v, tuple):
        return f"{v:.0%}"
    return "-" if pd.isna(v.estimate) else f"{v.estimate:.0%} [{v.low:.0%}, {v.high:.0%}]"


def points(v: Interval) -> str:
    return f"{100 * v.estimate:+.1f} points [{100 * v.low:+.0f}, {100 * v.high:+.0f}]"


def breakdown(scores: dict[str, pd.DataFrame], column: str) -> str:
    table = {
        n: s.groupby(column, observed=True)["top1"].agg(lambda x: f"{int(x.sum())}/{len(x)}") for n, s in scores.items()
    }
    return pd.DataFrame(table).fillna("-").to_string()


def flags(case: Case) -> tuple[str, bool]:
    return case.case_id, detector_flags(case, materialize(case, host(case.building)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("split", choices=["dev", "test"])
    parser.add_argument("--run", action="append", default=[], metavar="CANDIDATE=NAME", help="dev only")
    parser.add_argument("--repeat", action="append", default=[], metavar="CANDIDATE=NAME", help="dev only")
    parser.add_argument("--subset", action="store_true", help="only the cases every named run answered (dev only)")
    args = parser.parse_args()
    if args.split == "test" and (args.run or args.repeat or args.subset):
        parser.error("on the test split the runs are fixed and every case counts: no option is allowed")
    names = dict(r.split("=", 1) for r in args.run)
    if unknown := set(names) - set(CANDIDATES):
        parser.error(f"unknown candidate: {', '.join(sorted(unknown))}; known: {', '.join(CANDIDATES)}")
    repeats: dict[str, list[str]] = {}
    for candidate, name in (r.split("=", 1) for r in args.repeat):
        repeats.setdefault(candidate, []).append(name)
    unfinished: dict[str, int] = {}
    if args.split == "test":
        if why := final.stale_features(ROOT / "runs" / "features.csv"):
            sys.exit(why)
        names = {c: f"test_{c}" for c in CANDIDATES}
        repeats = {
            c: found for c in MODELS if (found := [f"test_{c}_{r}" for r in ("r2", "r3") if parts(f"test_{c}_{r}")])
        }

    cases = [
        Case.model_validate_json(line)
        for line in (ROOT / "benchmark" / "cases" / f"{args.split}.jsonl").read_text().splitlines()
    ]
    if args.split == "test":
        unfinished = leave_out_unfinished([c.case_id for c in cases], names, repeats)
    answers = {c: run_answers(n) for c, n in names.items()}
    if args.subset:
        common = set.intersection(*({a.case_id for a in v} for v in answers.values()))
        cases = [c for c in cases if c.case_id in common]
    wanted = {c.case_id for c in cases}
    text = "c2t_gbdt_text" if args.split == "test" else "c2t_gbdt_text_train_only"
    files = {"c1": "c1_rules", "c2": "c2_gbdt", "c2t": text}
    if args.split == "test":
        files["c2t_train_only"] = "c2t_gbdt_text_train_only"
    for c, f in files.items():
        answers[c] = read([ROOT / "runs" / f"answers_{f}_{args.split}.jsonl"])
    if args.subset:
        answers = {c: [a for a in v if a.case_id in wanted] for c, v in answers.items()}
    if extra := {c for c, v in answers.items() if {a.case_id for a in v} - wanted}:
        sys.exit(f"answers to cases outside the {args.split} split: {', '.join(sorted(extra))}")
    scores = {c: score_all(cases, v) for c, v in answers.items()}
    evidence: dict[str, Evidence] = {
        c: read_evidence(p for d in parts(n) for p in (d / "traces").glob("*.jsonl") if p.stem in wanted)
        for c, n in names.items()
    }

    quiet = [c for c in cases if c.expected in ("weather", "no_fault")]
    with ProcessPoolExecutor(6) as pool:
        heads = dict(zip(scores, pool.map(summary, scores.values()), strict=True))
        flagged = {i for i, hit in pool.map(flags, quiet) if hit}

    note = "" if args.split == "test" else " (a trial: only the test split decides)"
    print(f"{len(cases)} {args.split} cases{note}")
    for c, missing in unfinished.items():
        print(f"UNFINISHED, left out: {c}, {missing} answers missing")
    for c, n in names.items():
        counts = final.failures(parts(n))
        if lost := [
            a.case_id for a in answers[c] if a.status == "abstain" and counts.get(a.case_id, 0) >= final.ATTEMPTS
        ]:
            print(f"{c}: given up after {final.ATTEMPTS} failures, counted as abstentions: {', '.join(lost)}")
    print()
    widths = f"{'candidate':15s} {'top-1':18s} {'top-3':18s} {'false causes':18s} "
    print(widths + "useful  answered  right if answered  USD/case  median s  tools")
    for c, s in heads.items():
        useful, answered = s["usefulness"], s["answered"]
        assert isinstance(useful, Interval) and isinstance(answered, Interval)
        right = pct(s["top1_when_answered"])
        print(
            f"{c:15s} {pct(s['top1']):18s} {pct(s['top3']):18s} {pct(s['false_cause']):18s} "
            f"{useful.estimate:<7.0f} {answered.estimate:<9.0%} {right:18s} {s['cost_usd_mean']:<9.3f} "
            f"{s['latency_s_median']:<9.0f} {s['tool_calls_mean']:.1f}"
        )

    met: dict[str, bool] = {}
    print("\nR2, floors")
    for c, s in scores.items():
        delivered = (
            [(a.numbers_traced, a.numbers_cited) for a in answers[c] if a.status != "abstain"] if c in names else None
        )
        found = floors(s, delivered)
        met[c] = all(f.met is not False for f in found)
        print(f"  {c}: {'met' if met[c] else 'MISSED'}")
        for f in found:
            print(f"    {'-' if f.met is None else 'ok' if f.met else 'NO':3s} {f.name}: {f.count} of {f.of}")
        silent = s[(s["expected"] == "no_fault") & ~s["answered"]]
        if len(silent):
            print(f"        (of the no-fault cases, {len(silent)} are abstentions)")

    if "c5_opus" in scores:
        rivals = {c: scores[c] for c in ("c2", "c0_opus", "c2t") if c in scores}
        verdicts = r1(scores["c5_opus"], rivals)
        complete = len(rivals) == 3 and args.split == "test"
        print("\nR1, C5 on Opus against each rival (at least +10 points, interval above 0)")
        for v in verdicts:
            print(f"  {'ok' if v.met else 'NO':3s} {v.rival}: {points(v.difference)}")
        note = "" if complete else " (incomplete: not a verdict)"
        print(f"  -> {'MET' if all(v.met for v in verdicts) else 'NOT MET'}{note}")
    present = {c: scores[c] for c in MODELS if c in scores}
    if present:
        choice, rows = r3(present, met)
        print("\nR3, default model")
        for m in rows:
            behind, mark = points(m.behind_best), "ok" if m.eligible else "NO"
            print(f"  {mark:3s} {m.model}: {m.cost_usd:.3f} USD, {m.latency_s:.0f} s, against the best {behind}")
        print(f"  -> {choice or 'no model qualifies'}")

    explained = {c.case_id for c in cases if c.context_truth.regime != "decoys"}
    print("\nReported, deciding nothing")
    for a, b in (("c5_opus", "c4_opus"), ("c4_opus", "c2"), ("c5_opus", "c1")):
        if a in scores and b in scores:
            print(f"  {a} against {b}: {points(paired_difference(scores[a], scores[b], 'top1'))}")
            x, y = (s[s["case_id"].isin(explained)] for s in (scores[a], scores[b]))
            if len(x):
                gain = points(paired_difference(x, y, "top1"))
                print(f"    on the {len(x)} cases whose documents explain the cause: {gain}")
    print(f"  alert triage: the detector flags {len(flagged)} of the {len(quiet)} weather and no-fault cases;")
    print("  of these, cases where no fault is blamed first:")
    for c, s in scores.items():
        rows_flagged = s[s["case_id"].isin(flagged)]
        print(f"    {c}: {int((~rows_flagged['false_cause'].astype(bool)).sum())} of {len(rows_flagged)}")
    print("  evidence, over every submitted report:")
    for c, e in evidence.items():
        print(
            f"    {c}: {e.traced} of {e.cited} numbers traced on {e.reports} reports; cases with one report rejected "
            f"{e.rejected_once}, two {e.rejected_twice}; ends {e.ends}; models {', '.join(e.models)}, "
            f"a fallback on {e.fell_back} cases"
        )
    print("  calibration of the first cause's confidence:")
    for c, s in scores.items():
        k = calibration(s)
        print(f"    {c}: Brier {k['brier']:.3f}, ECE {k['ece']:.3f}, on {k['n']}")
    first = cases[: final.REPEATED]
    for c, others in repeats.items():
        chosen = {x.case_id for x in first}
        runs = [scores[c][scores[c]["case_id"].isin(chosen)]] + [score_all(first, run_answers(n)) for n in others]
        rates = ", ".join(f"{r['top1'].mean():.0%}" for r in runs)
        print(f"  pass^{len(runs)} on the first {len(first)} cases, {c}: {pass_k(runs):.0%} (each run: {rates})")

    size = pd.qcut(
        scores["c1"]["effect_share"].abs().where(scores["c1"]["effect_share"] != 0),
        3,
        labels=["small", "medium", "large"],
    )
    size_of = dict(zip(scores["c1"]["case_id"], size, strict=True))
    for title, column in (("cause", "expected"), ("context", "regime"), ("size of the injected effect", "size")):
        print(f"\nTop-1 by {title}")
        print(breakdown({c: s.assign(size=s["case_id"].map(size_of)) for c, s in scores.items()}, column))


if __name__ == "__main__":
    main()
