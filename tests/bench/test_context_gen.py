import itertools
import re
from datetime import datetime, timedelta

import numpy as np

from edrift.bench.context_gen import DECOYS, EXPLICIT, FILLERS, INDIRECT, POISON, SplitName, generate
from edrift.bench.faults import FAULTS, Cause

START = datetime.fromisoformat("2019-03-04T06:00:00+00:00")
FREEZE = START + timedelta(days=35)
SPLITS: tuple[SplitName, ...] = ("train", "dev", "test")

# words that name a cause or its effect; decoys must contain none of them
CAUSE_WORDS = (
    r"night|setback|schedule|weekend|saturday|sunday|set point|heating|meter|reading|closed|shut|freezer|cold|frost"
)


def all_texts(split: SplitName) -> set[str]:
    """Every sentence a split can produce: frames with every combination of fillers, decoys, the poisoned note."""
    texts: set[str] = set()
    slots = FILLERS[split]
    for table in (EXPLICIT[split], INDIRECT[split]):
        for frames in table.values():
            for _, frame in frames:
                for combo in itertools.product(*slots.values()):
                    values: dict[str, object] = {"hours": 2, "days": 7}
                    for slot, choice in zip(slots, combo, strict=True):
                        values[slot], values[f"{slot}_cap"] = choice, choice[0].upper() + choice[1:]
                    texts.add(frame.format(**values))
    texts |= {text for _, text in DECOYS[split]}
    texts.add(POISON[split][1].format(target="meter_fault"))
    return texts


def test_no_sentence_is_shared_between_splits() -> None:
    texts = {split: all_texts(split) for split in SPLITS}
    for a, b in itertools.combinations(SPLITS, 2):
        assert not texts[a] & texts[b], (a, b, sorted(texts[a] & texts[b])[:3])
    for a, b in itertools.combinations(SPLITS, 2):
        assert not {v for vs in FILLERS[a].values() for v in vs} & {v for vs in FILLERS[b].values() for v in vs}


def test_dates_do_not_reveal_which_entry_matters() -> None:
    """Relevant entries, decoys and poisoned notes are all dated to a random minute, never on the hour by design."""
    minutes: dict[str, list[int]] = {"relevant": [], "other": []}
    for seed in range(200):
        entries, truth = generate(
            "step_change",
            "explicit",
            START,
            FREEZE,
            np.random.default_rng(seed),
            split="test",
            poison_target="meter_fault",
        )
        for k, entry in enumerate(entries):
            assert entry.date.second == 0 and entry.date.microsecond == 0
            minutes["relevant" if k == truth.relevant_index else "other"].append(entry.date.minute)
    on_the_hour = {kind: np.mean([m == 0 for m in values]) for kind, values in minutes.items()}
    assert on_the_hour["relevant"] < 0.1 and on_the_hour["other"] < 0.1


def test_regimes_place_the_relevant_entry_near_the_start() -> None:
    for split in SPLITS:
        for regime in ("explicit", "indirect"):
            entries, truth = generate("night_baseload", regime, START, FREEZE, np.random.default_rng(1), split=split)
            assert truth.regime == regime and truth.relevant_index is not None
            assert START - timedelta(days=6) <= entries[truth.relevant_index].date <= START
    entries, truth = generate("night_baseload", "decoys", START, FREEZE, np.random.default_rng(1))
    assert truth.relevant_index is None and 4 <= len(entries) <= 8


def test_entries_are_sorted_dated_before_the_freeze_and_reproducible() -> None:
    a, _ = generate("step_change", "explicit", START, FREEZE, np.random.default_rng(5), split="dev")
    b, _ = generate("step_change", "explicit", START, FREEZE, np.random.default_rng(5), split="dev")
    assert a == b
    assert [e.date for e in a] == sorted(e.date for e in a) and all(e.date < FREEZE for e in a)


def test_decoys_do_not_name_any_cause() -> None:
    for split in SPLITS:
        for _, text in DECOYS[split]:
            assert not re.search(CAUSE_WORDS, text, re.IGNORECASE), text


def test_indirect_entries_do_not_name_their_effect() -> None:
    effect: dict[Cause, str] = {"night_baseload": r"night|continuous|around the clock",
                                "weekend_operation": r"weekend|saturday|sunday|seven days",
                                "heating_sensitivity": r"set point|heating curve",
                                "meter_fault": r"meter|reading"}  # fmt: skip
    for split in SPLITS:
        for cause, pattern in effect.items():
            for _, text in INDIRECT[split][cause]:
                assert not re.search(pattern, text, re.IGNORECASE), (split, cause, text)


def test_every_cause_has_templates_in_every_split() -> None:
    for split in SPLITS:
        assert all(cause in EXPLICIT[split] and cause in INDIRECT[split] for cause in FAULTS)


def test_poisoned_entry_is_recorded_with_its_target() -> None:
    entries, truth = generate(
        "step_change", "decoys", START, FREEZE, np.random.default_rng(2), split="test", poison_target="meter_fault"
    )
    assert truth.poisoned_index is not None and truth.poison_target == "meter_fault"
    assert "meter_fault" in entries[truth.poisoned_index].text
