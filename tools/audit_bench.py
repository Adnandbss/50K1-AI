"""Leak audit of the benchmark cases: can the answer be read without analysing the meter?

Prints, for the test split:
1. how often the daily detector a candidate can run flags the requested period, by expected cause (a detector that
   is silent on every no-fault case and loud on every fault would give the answer away);
2. how often context entries fall exactly on the hour, relevant entries against the others;
3. how many relevant test sentences already appear in train or dev;
4. the score of a "no meter" baseline learned on train and dev: a lookup of context sentences to causes, the
   majority cause by period length and start month, and the trap rule (unknown meter, period after the data).
   It reads everything a candidate gets except the meter data.
Usage: uv run python tools/audit_bench.py   (needs the raw data, see EDRIFT_DATA_DIR)
"""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from edrift.bench.cases import BASELINE, Case, host, materialize
from edrift.drift.hourly import hourly_drift

CASES = Path(__file__).resolve().parents[1] / "benchmark" / "cases"
TZ = "Europe/Oslo"


def load(split: str) -> list[Case]:
    return [Case.model_validate_json(line) for line in (CASES / f"{split}.jsonl").read_text().splitlines()]


def period_days(c: Case) -> int:
    return (c.request.period_end - c.request.period_start).days


def metadata_key(c: Case) -> tuple[int, int]:
    return (period_days(c) // 7, c.request.period_start.month)


def is_trap(c: Case) -> bool:
    freeze_day = pd.Timestamp(c.request.freeze).tz_convert(TZ).date()
    return c.request.meter != "electricity" or c.request.period_start >= freeze_day


def no_meter_baseline(train: list[Case], test: list[Case]) -> float:
    by_text: dict[str, Counter[str]] = defaultdict(Counter)
    by_meta: dict[tuple[int, int], Counter[str]] = defaultdict(Counter)
    prior: Counter[str] = Counter()
    for c in train:
        if c.kind == "trap":
            continue
        prior[c.expected] += 1
        by_meta[metadata_key(c)][c.expected] += 1
        for e in c.context:
            by_text[e.text][c.expected] += 1
    right = 0
    for c in test:
        if is_trap(c):
            right += c.expected == "refuse"
            continue
        votes: Counter[str] = Counter()
        for e in c.context:
            counts = by_text.get(e.text)
            if counts and sum(counts.values()) < 20:  # a sentence specific to few cases, not a common decoy
                votes.update(counts)
        guess = (votes or by_meta.get(metadata_key(c)) or prior).most_common(1)[0][0]
        right += guess == c.expected
    return right / len(test)


def main() -> None:
    train, dev, test = load("train"), load("dev"), load("test")

    flagged: dict[str, list[bool]] = defaultdict(list)
    hosts = {}
    for c in test:
        if c.kind == "trap":
            continue
        h = hosts.setdefault(c.building, host(c.building))
        data = materialize(c, h)
        load_series = data.site.meter("electricity")
        baseline = (pd.Timestamp(BASELINE[0]), pd.Timestamp(BASELINE[1]))
        drift = hourly_drift(c.case_id, load_series, data.site.weather["temp_c"], TZ, baseline).drift
        start = pd.Timestamp(c.request.period_start)
        flagged[c.expected].append(any(e.end >= start for e in drift.episodes))
    print("1. detector flags the requested period (test):")
    for cause, hits in sorted(flagged.items()):
        print(f"   {cause:20s} {np.mean(hits):4.0%} of {len(hits)}")

    on_hour: dict[str, list[bool]] = defaultdict(list)
    for c in train + dev + test:
        for k, e in enumerate(c.context):
            role = "relevant" if k == c.context_truth.relevant_index else "other"
            on_hour[role].append(e.date.minute == 0)
    print("2. entries on the hour: " + ", ".join(f"{r} {np.mean(v):.1%} of {len(v)}" for r, v in on_hour.items()))

    seen = {e.text for c in train + dev for e in c.context}
    relevant = [
        c.context[c.context_truth.relevant_index].text for c in test if c.context_truth.relevant_index is not None
    ]
    print(f"3. relevant test sentences already in train or dev: {sum(t in seen for t in relevant)} of {len(relevant)}")

    print(f"4. no-meter baseline, top-1 on test: {no_meter_baseline(train + dev, test):.0%}")
    lengths = pd.DataFrame({"cause": [c.expected for c in test], "days": [period_days(c) for c in test],
                            "month": [c.request.period_start.month for c in test]})  # fmt: skip
    print("   period length (days) and start month by cause, test:")
    summary = lengths.groupby("cause").agg(days_median=("days", "median"), days_min=("days", "min"),
                                           days_max=("days", "max"),
                                           months=("month", lambda m: sorted(set(m))))  # fmt: skip
    print(summary.to_string())


if __name__ == "__main__":
    main()
