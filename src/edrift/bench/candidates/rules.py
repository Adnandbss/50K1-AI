"""C1: hand-written rules on the tools' measures, the way an energy analyst would read them.

Each cause gets a score from the conditions that point to it; the answer ranks causes by score. The thresholds come
from what the faults do to the measures (see `edrift.analysis`), checked against the train and dev splits only.
The confidence is the score's share of all scores: it is not calibrated, and is reported as it is.
"""

from __future__ import annotations

import math

from edrift.bench.answer import Answer, Hypothesis
from edrift.bench.faults import Cause


def _ok(x: float) -> bool:
    return not math.isnan(x)


def scores(f: dict[str, float]) -> dict[Cause, float]:
    gap, occ, work = f["gap_share"], f["share_occupied"], f["share_working"]
    s: dict[Cause, float] = {}
    meter_flags = sum(
        f[k] > 0 for k in ("stuck", "zero_run", "spike", "negative", "days_far_off", "readings_far_above")
    )
    s["meter_fault"] = 3.0 * (meter_flags > 0) + 0.5 * meter_flags
    s["non_routine_event"] = 2.0 * (gap < -0.04 and occ > 0.6) + 1.0 * (gap < -0.08)
    s["weather"] = 1.5 * (f["expected_change"] > 0.15 and abs(gap) < 0.05) + 0.5 * (f["temp_drop"] > 3)
    s["no_fault"] = 1.2 if abs(gap) < 0.03 and f["share_days_above"] < 0.1 else 0.2
    s["weekend_operation"] = 2.0 * (work < 0.5 and gap > 0.02) + 1.0 * (f["weekend_ratio_change"] > 0.08)
    shifted = (_ok(f["start_shift"]) and f["start_shift"] <= -1) or (_ok(f["stop_shift"]) and f["stop_shift"] >= 1)
    s["schedule_shift"] = 2.0 * shifted + 0.5 * (shifted and occ < 0.5)
    s["night_baseload"] = 1.5 * (occ < 0.3 and gap > 0.02) + 1.0 * (f["unoccupied_gap_share"] > 0.1)
    s["heating_sensitivity"] = 1.5 * (f["slope_minus_gap_z"] > 2 and gap > 0.03) + 0.5 * (f["relative_gap_t"] > 2)
    s["step_change"] = 1.0 * (gap > 0.05 and 0.3 <= occ <= 0.7 and work > 0.6) + 0.5 * (gap > 0.1)
    return s


def answer(case_id: str, f: dict[str, float]) -> Answer:
    if f["refused"] == 1:
        return Answer(case_id=case_id, status="refuse")
    ranked = sorted(scores(f).items(), key=lambda kv: -kv[1])
    total = sum(v for _, v in ranked) or 1.0
    hypotheses = [Hypothesis(cause=c, confidence=round(v / total, 3)) for c, v in ranked[:3] if v > 0]
    if not hypotheses:
        return Answer(case_id=case_id, status="abstain")
    return Answer(case_id=case_id, status="diagnosis", hypotheses=hypotheses)
