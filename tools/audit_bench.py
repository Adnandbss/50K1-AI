"""Leak audit of the benchmark cases: can the answer be read without analysing the meter?

Prints, for the test split:
1. how often the daily detector a candidate can run flags the requested period, by expected cause (a detector that
   is silent on every no-fault case and loud on every fault would give the answer away);
2. how often context entries fall exactly on the hour, relevant entries against the others;
3. how many relevant test sentences already appear in train or dev;
4. the score of two "no meter" baselines learned on train and dev, which read everything a candidate gets except
   the meter data: a lookup of context sentences to causes with a fallback on period length and start month; and a
   naive Bayes on the words of every entry and/or on the form (entry sources and count, period length and month,
   site category). The form should give no more than refusing traps and guessing the commonest cause; the words
   are meant to be read, and the documents-only candidate C0 measures that.
   Both refuse the traps by rule (unknown meter, period after the data). Each case is scored on its own;
5. how often the screen's own rules (a day at |z| >= 4, or an episode of 7 days or more reaching |z| >= 3) fire on
   the materialized test data, by cause: the screen removed such anomalies from the host windows, so any found is
   injected.
Usage: uv run python tools/audit_bench.py   (needs the raw data, see EDRIFT_DATA_DIR)
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from edrift.bench.cases import BASELINE, SCREEN_BEFORE, SCREEN_DAY_Z, SCREEN_EPISODE, Case, host, materialize
from edrift.data.datasets import drammen
from edrift.drift.hourly import hourly_drift

CASES = Path(__file__).resolve().parents[1] / "benchmark" / "cases"
TZ = "Europe/Oslo"
CATEGORY = {b: drammen.load(b).meta.category or "?" for b in drammen.building_ids()}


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


def words(c: Case) -> list[str]:
    return [w for e in c.context for w in re.findall(r"[a-z]+", e.text.lower())]


def form_and_metadata(c: Case) -> list[str]:
    form = [f"source:{e.source}" for e in c.context] + [f"entries:{len(c.context)}"]
    meta = [f"weeks:{period_days(c) // 7}", f"month:{c.request.period_start.month}"]
    return form + meta + [f"category:{CATEGORY.get(c.building, '?')}"]


def everything(c: Case) -> list[str]:
    return words(c) + form_and_metadata(c)


def naive_bayes(train: list[Case], test: list[Case], tokens: Callable[[Case], list[str]] = everything) -> float:
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    prior: Counter[str] = Counter()
    vocabulary: set[str] = set()
    for c in train:
        if c.kind == "trap":
            continue
        prior[c.expected] += 1
        counts[c.expected].update(tokens(c))
        vocabulary.update(tokens(c))
    right = 0
    for c in test:
        if is_trap(c):
            right += c.expected == "refuse"
            continue
        seen = [t for t in tokens(c) if t in vocabulary]
        scores = {
            cause: math.log(prior[cause] / sum(prior.values()))
            + sum(math.log((counts[cause][t] + 1) / (sum(counts[cause].values()) + len(vocabulary))) for t in seen)
            for cause in prior
        }
        right += max(scores, key=lambda cause: scores[cause]) == c.expected
    return right / len(test)


def main() -> None:
    train, dev, test = load("train"), load("dev"), load("test")

    flagged: dict[str, list[bool]] = defaultdict(list)
    strong: dict[str, list[bool]] = defaultdict(list)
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
        after = drift.periods >= start - SCREEN_BEFORE
        z_hit = bool((np.nan_to_num(np.abs(drift.z), nan=0.0)[after] >= SCREEN_DAY_Z).any())
        long_hit = any(e.end >= start - SCREEN_BEFORE and e.n_periods >= SCREEN_EPISODE[0]
                       and e.z_max >= SCREEN_EPISODE[1] for e in drift.episodes)  # fmt: skip
        strong[c.expected].append(z_hit or long_hit)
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

    learned = train + dev
    explained = [c for c in test if c.context_truth.regime != "decoys"]
    silent = [c for c in test if c.context_truth.regime == "decoys"]
    print(
        f"4. no-meter baselines, top-1 on test: sentence lookup {no_meter_baseline(learned, test):.0%}; naive Bayes "
        f"on form and metadata {naive_bayes(learned, test, form_and_metadata):.0%}, on words "
        f"{naive_bayes(learned, test, words):.0%}, on both {naive_bayes(learned, test):.0%}"
    )
    print(
        f"   naive Bayes on words: {naive_bayes(learned, explained, words):.0%} of the {len(explained)} cases whose "
        f"documents explain the cause, {naive_bayes(learned, silent, words):.0%} of the {len(silent)} others"
    )
    lengths = pd.DataFrame({"cause": [c.expected for c in test], "days": [period_days(c) for c in test],
                            "month": [c.request.period_start.month for c in test]})  # fmt: skip
    print("   period length (days) and start month by cause, test:")
    summary = lengths.groupby("cause").agg(days_median=("days", "median"), days_min=("days", "min"),
                                           days_max=("days", "max"),
                                           months=("month", lambda m: sorted(set(m))))  # fmt: skip
    print(summary.to_string())
    print("5. strong anomaly (the screen's rules) found in the test data, by cause:")
    for cause, hits in sorted(strong.items()):
        print(f"   {cause:20s} {sum(hits)} of {len(hits)}")


if __name__ == "__main__":
    main()
