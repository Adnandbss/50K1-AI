import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from edrift.bench.cases import (
    HORIZON,
    SIZES,
    Background,
    Case,
    allocate,
    background,
    host,
    label_holds,
    materialize,
    plan_split,
    split_buildings,
    stable_seed,
    working_hours_moved,
)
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


QUIET = Background(
    gap=0.02, occupied=0.03, unoccupied=-0.04, actual_change=0.15, expected_change=0.12, mismatch=3, worst_week=0.08
)


def test_a_label_needs_a_quiet_building() -> None:
    assert QUIET.quiet
    for noisy in ({"gap": -0.06}, {"occupied": 0.11}, {"unoccupied": -0.11}, {"mismatch": 17}, {"worst_week": 0.16}):
        b = replace(QUIET, **noisy)  # type: ignore[arg-type]
        assert not b.quiet
        assert not any(
            label_holds(cause, 0.5, 0.2, b) for cause in ("step_change", "meter_fault", "weather", "no_fault")
        )


def test_a_fault_must_outweigh_the_buildings_own_drift() -> None:
    b = replace(QUIET, gap=-0.04)
    assert label_holds("step_change", 0.05, 0.0, b) and not label_holds("step_change", 0.03, 0.0, b)
    assert label_holds("non_routine_event", -0.05, 0.0, b) and not label_holds("non_routine_event", -0.03, 0.0, b)
    assert not label_holds("night_baseload", 0.005, 0.0, replace(QUIET, gap=0.0))  # never under 1 %


def test_weather_and_no_fault_cannot_overlap() -> None:
    assert label_holds("weather", 0, 0.12, QUIET) and not label_holds("no_fault", 0, 0.12, QUIET)
    still = replace(QUIET, actual_change=0.02, expected_change=0.01)
    assert label_holds("no_fault", 0, 0.03, still) and not label_holds("weather", 0, 0.03, still)
    for b, rise in ((replace(QUIET, expected_change=0.05), 0.12), (still, 0.12), (QUIET, 0.05)):
        assert not label_holds("weather", 0, rise, b) and not label_holds("no_fault", 0, rise, b)


def test_the_plan_is_deterministic_and_complete() -> None:
    buildings = [f"b{k}" for k in range(9)]
    plan = plan_split("dev", buildings)
    assert plan == plan_split("dev", buildings) and len({p.case_id for p in plan}) == SIZES["dev"]
    assert all(sorted(p.buildings) == buildings for p in plan)


def broken_label_rules(cases: list[Case]) -> list[str]:
    """The cases of one building that do not meet addenda 6 and 8 on the unmodified data."""
    h, broken = host(cases[0].building), []
    for c in cases:
        b = background(h, c.request.period_start, c.request.period_end)
        ok = b is not None and b.quiet and c.background_share is not None and abs(c.background_share - b.gap) < 1e-4
        if b is not None and c.expected == "weather":
            ok &= min(b.actual_change, b.expected_change) >= 0.10
        elif b is not None and c.expected == "no_fault":
            ok &= max(b.actual_change, b.expected_change) < 0.10
        elif b is not None and c.expected != "meter_fault":
            ok &= abs(c.effect_share) >= max(0.01, abs(b.gap)) - 1e-4
        ok &= not working_hours_moved(h.workspace(c.request.period_start), c.request.period_start, c.request.period_end)
        if not ok:
            broken.append(c.case_id)
    return broken


@pytest.mark.skipif(not (data_dir() / "drammen").is_dir(), reason="raw datasets not available")
def test_every_case_meets_the_label_rules_on_the_raw_data() -> None:
    by_building: dict[str, list[Case]] = {}
    for c in load("train") + load("dev") + load("test"):
        if c.kind == "trap":
            assert c.background_share is None
        else:
            by_building.setdefault(c.building, []).append(c)
    with ProcessPoolExecutor(4) as pool:
        assert [x for broken in pool.map(broken_label_rules, by_building.values()) for x in broken] == []


@pytest.mark.skipif(not (data_dir() / "drammen").is_dir(), reason="raw datasets not available")
def test_a_building_whose_working_day_moved_is_seen() -> None:
    """Building 6432 started an hour earlier in October 2019 than before and than in October 2018: the false alarm
    that led to addendum 8."""
    h = host("6432")
    october, september = date(2019, 10, 7), date(2019, 9, 9)
    assert working_hours_moved(h.workspace(october), october, date(2019, 11, 3))
    assert not working_hours_moved(h.workspace(september), september, date(2019, 10, 6))
