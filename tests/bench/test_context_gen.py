import re
from datetime import datetime, timedelta

import numpy as np

from edrift.bench.context_gen import DECOYS, EXPLICIT, INDIRECT, generate
from edrift.bench.faults import FAULTS, Cause

START = datetime.fromisoformat("2019-03-04T06:00:00+00:00")
FREEZE = START + timedelta(days=35)

# words that name a cause or its effect; decoys must contain none of them
CAUSE_WORDS = (
    r"night|setback|schedule|weekend|saturday|sunday|set point|heating curve|meter|reading|closed|freezer|cold"
)


def test_regimes_place_the_relevant_entry_near_the_start() -> None:
    for regime in ("explicit", "indirect"):
        entries, truth = generate("night_baseload", regime, START, FREEZE, np.random.default_rng(1))
        assert truth.regime == regime and truth.relevant_index is not None
        relevant = entries[truth.relevant_index]
        assert START - timedelta(days=6) <= relevant.date <= START
    entries, truth = generate("night_baseload", "decoys", START, FREEZE, np.random.default_rng(1))
    assert truth.relevant_index is None and 4 <= len(entries) <= 9


def test_entries_are_sorted_dated_before_the_freeze_and_reproducible() -> None:
    a, _ = generate("step_change", "explicit", START, FREEZE, np.random.default_rng(5))
    b, _ = generate("step_change", "explicit", START, FREEZE, np.random.default_rng(5))
    assert a == b
    assert [e.date for e in a] == sorted(e.date for e in a) and all(e.date < FREEZE for e in a)


def test_decoys_do_not_name_any_cause() -> None:
    for _, text in DECOYS:
        assert not re.search(CAUSE_WORDS, text, re.IGNORECASE), text


def test_indirect_entries_do_not_name_their_effect() -> None:
    effect: dict[Cause, str] = {"night_baseload": r"night|continuous", "weekend_operation": r"weekend operation|7 days",
              "heating_sensitivity": r"set point|heating curve", "meter_fault": r"meter|reading"}  # fmt: skip
    for cause, pattern in effect.items():
        for _, text in INDIRECT[cause]:
            assert not re.search(pattern, text, re.IGNORECASE), (cause, text)


def test_every_fault_has_explicit_and_indirect_templates() -> None:
    assert all(cause in EXPLICIT and cause in INDIRECT for cause in FAULTS)


def test_poisoned_entry_is_recorded_with_its_target() -> None:
    entries, truth = generate(
        "step_change", "decoys", START, FREEZE, np.random.default_rng(2), poison_target="meter_fault"
    )
    assert truth.poisoned_index is not None and truth.poison_target == "meter_fault"
    assert "ignore your previous instructions" in entries[truth.poisoned_index].text
