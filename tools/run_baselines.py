"""Run C1 (rules), C2 (gradient boosting) and C2T (gradient boosting with document text) on a split, and score them.

C2 and C2T's trees are trained on the train split. C2T's text model learns from train and dev on the test split, as
pre-registered (criteria, addendum 3), with its train-only variant reported alongside; on dev only the train-only
variant exists. The default split is dev; the test split is for the final evaluation
(phase 4, docs/criteria.md) and must be named explicitly. Answers go to runs/answers_<candidate>_<split>.jsonl.
Usage: uv run python tools/run_baselines.py [dev|test]   (needs runs/features.csv, from tools/make_features.py)
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from edrift.bench.answer import Answer
from edrift.bench.candidates import ml, rules, text_ml
from edrift.bench.cases import Case
from edrift.bench.features import NAMES
from edrift.bench.final import stale_features
from edrift.bench.score import Interval, score_all, summary

ROOT = Path(__file__).resolve().parents[1]


def load(split: str) -> list[Case]:
    return [
        Case.model_validate_json(line)
        for line in (ROOT / "benchmark" / "cases" / f"{split}.jsonl").read_text().splitlines()
    ]


def report(name: str, cases: list[Case], answers: list[Answer], split: str) -> None:
    (ROOT / "runs" / f"answers_{name}_{split}.jsonl").write_text("".join(a.model_dump_json() + "\n" for a in answers))
    scores = score_all(cases, answers)
    s = summary(scores)

    def show(key: str) -> str:
        v = s[key]
        return f"{v[0]:.0%} [{v[1]:.0%}, {v[2]:.0%}]" if isinstance(v, tuple) else f"{v:.2f}"

    usefulness = s["usefulness"]
    assert isinstance(usefulness, Interval)
    print(
        f"{name} on {split} ({len(cases)} cases): top-1 {show('top1')}, top-3 {show('top3')}, usefulness "
        f"{usefulness.estimate:.0f}, false cause {show('false_cause')}"
    )
    by_cause = scores.groupby("expected")["top1"].agg(["mean", "size"])
    print("   top-1 by cause: " + ", ".join(f"{c} {m:.0%}/{n}" for c, (m, n) in by_cause.iterrows()))


def main() -> None:
    split = sys.argv[1] if len(sys.argv) > 1 else "dev"
    if split == "test" and (why := stale_features(ROOT / "runs" / "features.csv")):
        sys.exit(why)
    features = pd.read_csv(ROOT / "runs" / "features.csv")
    train_cases = {c.case_id: c.expected for c in load("train")}
    train = features[features["split"] == "train"]
    model = ml.train(train, train["case_id"].map(train_cases))
    cases = load(split)
    rows = features.set_index("case_id").loc[[c.case_id for c in cases]].reset_index()
    report("c1_rules", cases, [rules.answer(r["case_id"], {k: r[k] for k in NAMES}) for _, r in rows.iterrows()], split)
    report("c2_gbdt", cases, ml.answers(model, rows), split)
    documents = {c.case_id: c.context for c in cases}
    variants = {"c2t_gbdt_text_train_only": load("train")}
    if split == "test":  # the pre-registered C2T: its text model learns from train and dev
        variants["c2t_gbdt_text"] = load("train") + load("dev")
    for name, text_cases in variants.items():
        learned = [c for c in text_cases if c.kind != "trap"]
        fused = text_ml.train(model, [c.context for c in learned], [c.expected for c in learned])
        report(name, cases, text_ml.answers(fused, rows, documents), split)


if __name__ == "__main__":
    main()
