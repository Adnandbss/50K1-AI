import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from edrift.bench.cases import HORIZON, SIZES, Case, allocate, materialize, split_buildings, stable_seed
from edrift.bench.faults import FAULTS
from edrift.data.paths import data_dir

CASES = Path(__file__).resolve().parents[2] / "benchmark" / "cases"


def load(split: str) -> list[Case]:
    return [Case.model_validate_json(line) for line in (CASES / f"{split}.jsonl").read_text().splitlines()]


def test_allocation_and_seeds_are_deterministic() -> None:
    assert allocate(60, {"a": 1, "b": 1, "c": 1}) == {"a": 20, "b": 20, "c": 20}
    assert sum(allocate(150, {"a": 3, "b": 7, "c": 11}).values()) == 150
    assert stable_seed("x", 1) == stable_seed("x", 1) != stable_seed("x", 2)


def test_building_split_is_stratified_and_disjoint() -> None:
    ids = [f"b{k}" for k in range(45)]
    categories = {b: ("school" if k % 3 else "kindergarten") for k, b in enumerate(ids)}
    splits = split_buildings(ids, categories)
    assert sorted(b for members in splits.values() for b in members) == sorted(ids)
    assert {len(v) for v in splits.values()} == {14, 9, 22}
    assert all({categories[b] for b in v} == {"school", "kindergarten"} for v in splits.values())


def test_test_split_is_frozen() -> None:
    manifest = json.loads((CASES / "MANIFEST.json").read_text())
    for split in ("train", "dev", "test"):
        text = (CASES / f"{split}.jsonl").read_text()
        assert hashlib.sha256(text.encode()).hexdigest() == manifest[split]["sha256"], split


def test_cases_respect_the_design_rules() -> None:
    splits = {s: load(s) for s in ("train", "dev", "test")}
    buildings = {s: {c.building for c in cases} for s, cases in splits.items()}
    assert not (buildings["test"] & (buildings["train"] | buildings["dev"])) and not (
        buildings["train"] & buildings["dev"]
    )
    for split, cases in splits.items():
        assert len(cases) == SIZES[split]  # type: ignore[index]
        assert len({c.case_id for c in cases}) == len(cases)
        for c in cases:
            assert c.request.freeze <= HORIZON
            assert all(e.date < c.request.freeze for e in c.context)
            assert c.context_truth.poison_target != c.expected
            if c.kind != "trap":
                local_freeze = pd.Timestamp(c.request.freeze).tz_convert("Europe/Oslo")  # the request uses local dates
                assert c.request.period_end < local_freeze.date()
                assert c.fault.start.year == 2019
            if c.expected in FAULTS and c.expected != "meter_fault":
                assert c.effect_share >= 0.01
            if c.fault.end is not None and c.kind != "trap":  # a short-lived event lies inside the requested period
                assert c.request.period_start <= pd.Timestamp(c.fault.start).tz_convert("Europe/Oslo").date()


@pytest.mark.skipif(not (data_dir() / "drammen").is_dir(), reason="raw datasets not available")
def test_materialize_applies_the_fault_and_hides_the_future() -> None:
    case = next(c for c in load("dev") if c.expected == "step_change")
    data = materialize(case)
    freeze = pd.Timestamp(case.request.freeze)
    assert data.site.energy.index[-1] < freeze and data.site.weather.index[-1] < freeze
    from edrift.data.datasets import drammen

    raw = drammen.load(case.building).energy[case.meter_column]
    after = (raw.index >= pd.Timestamp(case.fault.start)) & (raw.index < freeze)
    ratio = (data.site.energy[case.meter_column][after[: len(data.site.energy)]] / raw[after]).dropna()
    assert ratio.to_numpy() == pytest.approx(1 + case.fault.params["share"])
