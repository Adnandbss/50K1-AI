"""What the criteria ask to report besides the verdict: the kinds of failure, how far a stated confidence can be
trusted, how well a fault is dated, right answers by number of tool calls, every metric by cause, documents and fault
size, and the two charts. It reads the same answers as tools/score_runs.py, decides nothing and calls no model.

    uv run python tools/measure_runs.py test
    uv run python tools/measure_runs.py dev --run c5_opus=c5_opus_medium_dev_final
    uv run python tools/measure_runs.py train --run c5_opus=c5_opus_medium_check2

On train, only the cases that every named run answered, and no baseline: they learned from train.

Run it after tools/score_runs.py. Like it, it refuses the test split until C5 and C0 on Opus are complete, and leaves
out any other unfinished run. Tables and charts go to runs/measures_<split>/.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import pandas as pd
from score_runs import CANDIDATES, ROOT, leave_out_unfinished, parts, pct, run_answers

from edrift.bench import final
from edrift.bench.answer import Answer
from edrift.bench.cases import Case
from edrift.bench.charts import Point, cost_chart, reliability_chart
from edrift.bench.failures import KINDS, MEANING, SMALL, facts, kind_of_miss
from edrift.bench.measures import breakdown, by_tool_calls, dating, reliability, with_sizes, yardstick
from edrift.bench.score import Interval, score_all, summary

FACTS = ("small_fault", "detector_silent", "daily_error_cited", "test_not_run", "ruled_out")


def trace_of(name: str, answer: Answer) -> Path | None:
    """The trace of the answer that counts: the first part of the run that answered the case. None for an answer lost to
    three service failures: the trace left there is that of an attempt cut short."""
    case_id = answer.case_id
    if answer == Answer(case_id=case_id, status="abstain"):
        return None
    for folder in parts(name):
        if case_id in final.answered([folder]):
            return folder / "traces" / f"{case_id}.jsonl"
    return None


def sort_answers(cases: list[Case], answers: list[Answer], scores: pd.DataFrame, name: str | None) -> pd.DataFrame:
    """The scores, with the kind of each miss and the facts read from its trace."""
    by_id = {a.case_id: a for a in answers}
    rows = [
        {
            "case_id": c.case_id,
            "first_cause": by_id[c.case_id].top or by_id[c.case_id].status,
            "kind": kind_of_miss(c, by_id[c.case_id]),
            **asdict(facts(c, trace_of(name, by_id[c.case_id]) if name else None)),
        }
        for c in cases
    ]
    return scores.merge(pd.DataFrame(rows), on="case_id", validate="one_to_one")


def share(rows: pd.DataFrame, fact: str) -> str:
    known = rows[fact].dropna()
    return f"{int(known.astype(bool).sum())} of {len(known)}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("split", choices=["train", "dev", "test"])
    parser.add_argument("--run", action="append", default=[], metavar="CANDIDATE=NAME", help="not on test")
    args = parser.parse_args()
    if args.split == "test" and args.run:
        parser.error("on the test split the runs are fixed: no option is allowed")
    names = dict(r.split("=", 1) for r in args.run)
    if unknown := set(names) - set(CANDIDATES):
        parser.error(f"unknown candidate: {', '.join(sorted(unknown))}; known: {', '.join(CANDIDATES)}")
    if args.split == "train" and not names:
        parser.error("on train, name at least one --run")
    file = ROOT / "benchmark" / "cases" / f"{args.split}.jsonl"
    cases = [Case.model_validate_json(line) for line in file.read_text().splitlines()]
    if args.split == "test":
        names = {c: f"test_{c}" for c in CANDIDATES}
        for c, missing in leave_out_unfinished([c.case_id for c in cases], names, {}).items():
            print(f"UNFINISHED, left out: {c}, {missing} answers missing")
        if why := final.stale_features(ROOT / "runs" / "features.csv"):
            sys.exit(why)
    answers = {c: run_answers(n) for c, n in names.items()}
    if args.split == "train":
        shared = set.intersection(*({a.case_id for a in found} for found in answers.values()))
        cases = [c for c in cases if c.case_id in shared]
        answers = {c: [a for a in found if a.case_id in shared] for c, found in answers.items()}
        if not cases:
            sys.exit("no train case was answered by every named run")
    text = "c2t_gbdt_text" if args.split == "test" else "c2t_gbdt_text_train_only"
    files = {} if args.split == "train" else {"c1": "c1_rules", "c2": "c2_gbdt", "c2t": text}
    if args.split == "test":
        files["c2t_train_only"] = "c2t_gbdt_text_train_only"
    for c, f in files.items():
        answers[c] = final.read_answers([ROOT / "runs" / f"answers_{f}_{args.split}.jsonl"])
    scores = {c: with_sizes(score_all(cases, a)) for c, a in answers.items()}
    with ProcessPoolExecutor(6) as pool:
        heads = dict(zip(scores, pool.map(summary, scores.values()), strict=True))
    sorted_ = {c: sort_answers(cases, answers[c], s, names.get(c)) for c, s in scores.items()}

    note = "" if args.split == "test" else " (a trial: only the test split counts)"
    print(f"{len(cases)} {args.split} cases{note}\n\nHow the misses are wrong")
    kinds = {c: s["kind"].value_counts().reindex(KINDS, fill_value=0) for c, s in sorted_.items()}
    table = pd.DataFrame(kinds)
    table.loc["all misses"] = table.sum()
    print(table.to_string())
    print("\n".join(f"  {k}: {m}" for k, m in MEANING.items()))
    for c in names:
        s, missed = sorted_[c], sorted_[c]["kind"].notna()
        print(f"\n{c}: facts among the misses, then among the right answers")
        for fact in FACTS:
            print(f"  {fact}: {share(s[missed], fact)}, {share(s[~missed], fact)}")
        for size, below in (("all", float("inf")), ("under 5 %", SMALL)):
            cited, not_cited = (f"{r} of {n}" for r, n in yardstick(s, below).values())
            print(f"  faults that change consumption, {size}: right {cited} when the daily error is cited, "
                  f"{not_cited} when not")  # fmt: skip
        listed = s[missed & s["top3"]]
        print(f"  right cause second or third: {len(listed)} of {int(missed.sum())} misses")
        for row in s[missed].to_dict("records"):
            said = "" if pd.isna(row["confidence"]) else f" ({row['confidence']:.2f})"
            print(f"    {row['case_id']}: {row['kind']}, {row['expected']} read as {row['first_cause']}{said}")

    print("\nHow a rightly named fault is dated")
    for c, s in scores.items():
        d = dating(cases, answers[c], s)
        if d.dated:
            assert d.iou is not None
            print(f"  {c}: {d.dated} of {d.named} dated; overlap with the true window {pct(d.iou)}; "
                  f"start off by {d.days_off:.1f} days (median), {d.within_3_days} within 3 days "
                  f"(the first day of the requested period: {d.period_within_3_days})")  # fmt: skip
        else:
            print(f"  {c}: none of {d.named} dated")
    print("\nStated confidence against share right")
    for c, s in scores.items():
        bands = "; ".join(f"{b.confidence:.0%} -> {b.right:.0%} ({b.cases})" for b in reliability(s))
        print(f"  {c}: {bands}")
    for c in names:
        if scores[c]["tool_calls"].any():
            groups = by_tool_calls(scores[c]).itertuples(index=False)
            print(f"\n{c}, right by number of tool calls: " + "; ".join(f"{n}: {r} of {k}" for n, r, k in groups))

    out = ROOT / "runs" / f"measures_{args.split}"
    out.mkdir(parents=True, exist_ok=True)
    pd.concat([s.assign(candidate=c) for c, s in sorted_.items()]).to_csv(out / "cases.csv", index=False)
    parts_of = [
        breakdown(s, column).rename(columns={column: "group"}).assign(candidate=c, by=label)
        for c, s in scores.items()
        for label, column in (("cause", "expected"), ("documents", "regime"), ("size", "size"))
    ]
    pd.concat(parts_of).set_index(["candidate", "by", "group"]).round(4).to_csv(out / "breakdown.csv")
    models = {c: reliability(scores[c]) for c in names if c.startswith("c5")} or {
        c: reliability(scores[c]) for c in names
    }
    (out / "reliability.svg").write_text(
        reliability_chart(models, f"Can the stated confidence be trusted? ({args.split})")
    )
    points = []
    for c, head in heads.items():
        top, cost = head["top1"], head["cost_usd_mean"]
        assert isinstance(top, Interval) and isinstance(cost, float)
        points.append(Point(c, cost, top, c in names))
    (out / "cost.svg").write_text(cost_chart(points, f"Accuracy and cost of one investigation ({args.split})"))
    print(f"\ntables and charts in {out.relative_to(ROOT)}")


if __name__ == "__main__":
    sys.exit(main())
