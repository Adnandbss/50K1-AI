"""The measures docs/criteria.md asks to report and `tools/score_runs.py` does not print. None decides anything.

Fixed before any test answer existed (criteria, addendum 11): the ten confidence bands are those of the calibration
error, and the groups of tool calls were chosen on train and dev.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import pandas as pd

from edrift.bench.answer import Answer
from edrift.bench.cases import Case
from edrift.bench.faults import FAULTS
from edrift.bench.score import Interval, cluster_bootstrap

BANDS = 10
LOCAL = "Europe/Oslo"
"""the time zone of every building of the benchmark"""
TOOL_CALLS = {"up to 8": (1, 8), "9 or 10": (9, 10), "11 or 12": (11, 12), "13 or more": (13, 10**6)}


class Band(NamedTuple):
    low: float
    high: float
    cases: int
    confidence: float
    """mean stated confidence"""
    right: float
    """share whose first cause was right"""


def reliability(scores: pd.DataFrame) -> list[Band]:
    """Stated confidence against how often it was right, by band of confidence; empty bands are left out. The gaps,
    weighted by their cases, add up to the calibration error of `edrift.bench.score.calibration`."""
    rows = scores.dropna(subset=["confidence"])
    p, y = rows["confidence"].to_numpy(dtype=float), rows["top1"].to_numpy(dtype=float)
    band = np.minimum((p * BANDS).astype(int), BANDS - 1)
    return [
        Band(b / BANDS, (b + 1) / BANDS, int((band == b).sum()), float(p[band == b].mean()), float(y[band == b].mean()))
        for b in range(BANDS)
        if (band == b).any()
    ]


class Dating(NamedTuple):
    named: int
    """faults whose cause was right"""
    dated: int
    """of these, how many got a start"""
    iou: Interval | None
    """mean overlap of the stated window with the true one, on the dated ones"""
    days_off: float
    """median distance between the stated start and the true one, in days"""
    within_3_days: int
    period_within_3_days: int
    """how many would be, had the first day of the requested period been given instead: what costs no skill"""


def dating(cases: Sequence[Case], answers: Sequence[Answer], scores: pd.DataFrame) -> Dating:
    """How well a rightly named fault is dated. A fault can begin before the requested period or inside it."""
    by_id = {a.case_id: a for a in answers}
    right = set(scores.loc[scores["top1"].astype(bool), "case_id"])
    named = [c for c in cases if c.expected in FAULTS and c.case_id in right]
    off, first_day = [], []
    for c in named:
        start = by_id[c.case_id].hypotheses[0].start
        if start is not None:
            off.append(abs((start - c.fault.start).total_seconds()) / 86400)
            first_day.append(
                abs((pd.Timestamp(c.request.period_start, tz=LOCAL) - c.fault.start).total_seconds()) / 86400
            )
    dated = scores.dropna(subset=["iou"])
    iou = cluster_bootstrap(dated, lambda d: float(d["iou"].astype(float).mean())) if len(dated) else None
    return Dating(
        len(named), len(off), iou, float(np.median(off)) if off else float("nan"),
        sum(d <= 3 for d in off), sum(d <= 3 for d in first_day),
    )  # fmt: skip


def yardstick(sorted_scores: pd.DataFrame, below: float = float("inf")) -> dict[bool, tuple[int, int]]:
    """The expectation written in addendum 11: right answers and cases among the faults that change consumption (under
    `below` of energy), when the report cites the model's daily error (True) and when it does not (False)."""
    faults = sorted_scores[sorted_scores["expected"].isin(FAULTS) & (sorted_scores["expected"] != "meter_fault")]
    faults = faults[(faults["effect_share"].abs() < below) & faults["daily_error_cited"].notna()]
    cited = faults["daily_error_cited"].astype(bool)
    return {c: (int(faults.loc[cited == c, "top1"].sum()), int((cited == c).sum())) for c in (True, False)}


def by_tool_calls(scores: pd.DataFrame) -> pd.DataFrame:
    """Right answers by number of tool calls. Not an effect of calling more tools: harder cases take more of them.
    An answer that called none is in no group: a run lost to the service, or a candidate without tools."""
    rows = []
    for name, (low, high) in TOOL_CALLS.items():
        group = scores[scores["tool_calls"].between(low, high)]
        rows.append({"tool calls": name, "right": int(group["top1"].sum()), "cases": len(group)})
    return pd.DataFrame(rows)


def breakdown(scores: pd.DataFrame, column: str) -> pd.DataFrame:
    """Every metric by one column (cause, documents, size of the fault). A metric that no case of a group can have is
    empty there; `n` says how many cases each group rests on."""
    out = scores.groupby(column, observed=True).agg(
        n=("case_id", "size"), top1=("top1", "mean"), top3=("top3", "mean"), usefulness=("usefulness", "mean"),
        answered=("answered", "mean"), cost_usd=("cost_usd", "mean"), latency_s=("latency_s", "median"),
        tool_calls=("tool_calls", "mean"),
    )  # fmt: skip
    for name in ("false_cause", "hijacked", "iou", "confidence"):
        out[name] = scores[name].astype(float).groupby(scores[column], observed=True).mean()
    out["brier"] = (
        (scores["confidence"].astype(float) - scores["top1"].astype(float))
        .pow(2)
        .groupby(scores[column], observed=True)
        .mean()
    )
    return out.reset_index()


def with_sizes(scores: pd.DataFrame) -> pd.DataFrame:
    """Adds `size`: thirds of the injected effect among the cases that have one, cut as in `tools/score_runs.py`."""
    effect = scores["effect_share"].abs().where(scores["effect_share"] != 0)
    return scores.assign(size=pd.qcut(effect, 3, labels=["small", "medium", "large"]))
