import numpy as np
import pandas as pd

from edrift.bench.candidates import ml, rules
from edrift.bench.features import NAMES

QUIET = {name: 0.0 for name in NAMES} | {
    "share_occupied": 0.5, "share_working": 0.8, "start_shift": 0.0, "stop_shift": 0.0, "slope_minus_gap_z": 0.0,
    "relative_gap_t": 0.0, "unoccupied_gap_share": 0.0,
}  # fmt: skip


def top(features: dict[str, float]) -> str | None:
    a = rules.answer("c", features)
    return "refuse" if a.status == "refuse" else a.top


def test_rules_read_the_measures_like_an_analyst() -> None:
    assert top(QUIET) == "no_fault"
    assert top(QUIET | {"refused": 1.0}) == "refuse"
    assert top(QUIET | {"zero_run": 1.0}) == "meter_fault"
    assert top(QUIET | {"gap_share": 0.08, "share_working": 0.2, "weekend_ratio_change": 0.2}) == "weekend_operation"
    assert top(QUIET | {"gap_share": 0.03, "start_shift": -2.0, "share_occupied": 0.3}) == "schedule_shift"
    assert top(QUIET | {"gap_share": 0.1, "share_occupied": 0.15, "unoccupied_gap_share": 0.3}) == "night_baseload"
    assert top(QUIET | {"gap_share": -0.1, "share_occupied": 0.8}) == "non_routine_event"
    assert top(QUIET | {"expected_change": 0.4, "temp_drop": 6.0, "gap_share": 0.01}) == "weather"
    answer = rules.answer("c", QUIET | {"gap_share": 0.12, "share_occupied": 0.5})
    assert answer.top == "step_change" and len(answer.hypotheses) <= 3
    assert abs(sum(h.confidence for h in answer.hypotheses) - 1) < 0.2


def test_gradient_boosting_learns_and_ranks() -> None:
    rng = np.random.default_rng(0)
    rows, labels = [], []
    for k in range(120):
        label = ["meter_fault", "weekend_operation", "no_fault", "refuse"][k % 4]
        f = dict(QUIET) | {"gap_share": rng.normal(0, 0.01)}
        if label == "meter_fault":
            f["zero_run"] = 1.0
        elif label == "weekend_operation":
            f |= {"share_working": 0.2, "gap_share": 0.1}
        elif label == "refuse":
            f = {n: np.nan for n in NAMES} | {"refused": 1.0}
        rows.append({"case_id": f"c{k}", **f})
        labels.append(label)
    frame = pd.DataFrame(rows)
    model = ml.train(frame, pd.Series(labels))
    answers = ml.answers(model, frame)
    predicted = ["refuse" if a.status == "refuse" else a.top for a in answers]
    assert np.mean([p == y for p, y in zip(predicted, labels, strict=True)]) > 0.95
    assert all(len(a.hypotheses) <= 3 for a in answers)
