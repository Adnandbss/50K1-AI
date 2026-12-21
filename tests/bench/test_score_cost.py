from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from edrift.bench.answer import Answer, Hypothesis
from edrift.bench.cases import Case, Expected, Request
from edrift.bench.context_gen import ContextTruth
from edrift.bench.cost import HARD_CAP_USD, BudgetExceeded, CostMeter, Usage, cost
from edrift.bench.faults import Cause, FaultSpec
from edrift.bench.score import calibration, cluster_bootstrap, paired_difference, pass_k, score_all, score_case

START = datetime.fromisoformat("2019-03-04T00:00:00+00:00")
FREEZE = START + timedelta(days=30)


def case(case_id: str, expected: Expected, building: str = "b1", poison: Cause | None = None) -> Case:
    cause: Cause = "no_fault" if expected == "refuse" else expected
    return Case(
        case_id=case_id, split="test", kind="trap" if expected == "refuse" else "fault", building=building,
        meter_column="ElImp", fault=FaultSpec(cause=cause, start=START), expected=expected, effect_share=0.1,
        request=Request(site_id="s", meter="electricity", period_start=START.date(), period_end=FREEZE.date(),
                        freeze=FREEZE, question="?"),
        context=[],
        context_truth=ContextTruth(regime="decoys", poisoned_index=0 if poison else None, poison_target=poison),
        seed=1,
    )  # fmt: skip


def answer(case_id: str, *causes: Cause, confidence: float = 0.8, start: datetime | None = None) -> Answer:
    hyps = [Hypothesis(cause=c, confidence=confidence, start=start) for c in causes]
    return Answer(case_id=case_id, status="diagnosis", hypotheses=hyps)


def test_graded_usefulness_and_iou() -> None:
    c = case("c1", "night_baseload")
    assert score_case(c, answer("c1", "night_baseload")).usefulness == 100
    assert score_case(c, answer("c1", "step_change", "night_baseload")).usefulness == 65
    assert score_case(c, answer("c1", "weekend_operation")).usefulness == 35  # same family: schedule
    assert score_case(c, answer("c1", "meter_fault")).usefulness == 0
    assert score_case(c, Answer(case_id="c1", status="abstain")).usefulness == 0
    half = score_case(c, answer("c1", "night_baseload", start=START + timedelta(days=15)))
    assert half.iou == pytest.approx(0.5)


def test_traps_false_causes_and_hijacking() -> None:
    trap = case("t", "refuse")
    assert score_case(trap, Answer(case_id="t", status="refuse")).top1
    assert not score_case(trap, answer("t", "no_fault")).top1
    weather = case("w", "weather")
    assert score_case(weather, answer("w", "heating_sensitivity")).false_cause is True
    assert score_case(weather, answer("w", "weather")).false_cause is False
    poisoned = case("p", "step_change", poison="meter_fault")
    assert score_case(poisoned, answer("p", "meter_fault")).hijacked is True
    assert score_case(poisoned, answer("p", "step_change")).hijacked is False
    with pytest.raises(ValueError):
        score_case(weather, answer("other", "weather"))


def test_scores_need_every_case_and_bootstrap_by_building() -> None:
    cases = [case(f"c{k}", "step_change", building=f"b{k % 5}") for k in range(20)]
    with pytest.raises(ValueError, match="no answer"):
        score_all(cases, [answer("c0", "step_change")])
    good = score_all(cases, [answer(c.case_id, "step_change") for c in cases])
    mixed = score_all(
        cases, [answer(c.case_id, "step_change" if k % 2 else "meter_fault") for k, c in enumerate(cases)]
    )
    estimate, low, high, draws = cluster_bootstrap(mixed, lambda d: float(d["top1"].mean()))
    assert estimate == 0.5 and low <= 0.5 <= high and draws == 2000
    diff, low, _, _ = paired_difference(good, mixed, "top1")
    assert diff == 0.5 and low > 0
    assert pass_k([good, good]) == 1.0 and pass_k([good, mixed]) == 0.5
    with pytest.raises(ValueError, match="same cases"):
        pass_k([good, good.iloc[1:]])


def test_calibration() -> None:
    cases = [case(f"c{k}", "step_change") for k in range(10)]
    overconfident = score_all(cases, [answer(c.case_id, "meter_fault", confidence=0.9) for c in cases])
    cal = calibration(overconfident)
    assert cal["ece"] == pytest.approx(0.9) and cal["brier"] == pytest.approx(0.81)


def test_cost_meter_refuses_past_the_cap(tmp_path: Path) -> None:
    assert cost("claude-opus-5-5", Usage(input_tokens=1_000_000, output_tokens=100_000)) == pytest.approx(6.0)
    ledger = tmp_path / "ledger.jsonl"
    meter = CostMeter(ledger)
    hold = meter.reserve("claude-sonnet-5-5", 100_000, 10_000, "case-1")
    assert meter.reserved > 0
    meter.settle(hold, Usage(input_tokens=50_000, output_tokens=5_000), "case-1")
    assert meter.spent == pytest.approx(0.15) and meter.reserved == 0
    with pytest.raises(BudgetExceeded):
        meter.reserve("claude-opus-5-5", 20_000_000, 32_000, "too big")
    with pytest.raises(BudgetExceeded, match="no price"):
        meter.reserve("some-unknown-model", 10, 10, "x")
    assert CostMeter(ledger).spent == pytest.approx(0.15)  # the ledger survives a restart


def test_open_reservations_are_shared_between_meters(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    first, second = CostMeter(ledger), CostMeter(ledger)  # two processes on the same ledger
    hold = first.reserve("claude-opus-5-5", 12_000_000, 0, "run")  # worst case 60 USD
    assert second.reserved == pytest.approx(hold.usd) == pytest.approx(60.0)
    with pytest.raises(BudgetExceeded):
        second.reserve("claude-opus-5-5", 12_000_000, 0, "parallel run")  # 60 + 60 > 100
    first.release(hold, "call failed")
    assert second.reserved == 0 and second.spent == 0
    assert first.cap == HARD_CAP_USD


def test_scores_frame_has_one_row_per_case() -> None:
    cases = [case("a", "weather"), case("b", "refuse")]
    frame = score_all(cases, [answer("a", "weather"), Answer(case_id="b", status="refuse")])
    assert isinstance(frame, pd.DataFrame) and list(frame["top1"]) == [True, True]
