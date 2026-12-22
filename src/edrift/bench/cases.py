"""Benchmark cases: a real building, a fault (or none) injected after a clean baseline year, a request, context.

Design rules, each one against a known way to fool oneself:

- Splits are by building. A building in the test split never appears in train or dev, so a candidate cannot learn
  a building's quirks on one split and be scored on them in another.
- The baseline is 2018; faults start in 2019. Nothing is injected into the baseline.
- Host windows are screened for strong real anomalies: no day at |z| >= 4 and no episode of 7 days or more
  reaching |z| >= 3, in the unmodified data, from two weeks before the fault to the data freeze. Real data have
  their own unlabelled drifts, and a big one would make the ground truth wrong. The screen is deliberately much
  stricter than the detector a candidate can run (3 days at |z| >= 1): a first version used that same detector,
  so its silence meant "nothing injected" and gave the answer away.
- Every cause shares one calendar: starts fall in the two heating seasons of 2019 (14 January to 31 March, 16
  September to 20 November), and the data freeze comes 21 to 56 days later. The month and the length of the
  period therefore say little about the cause (a first version let weather cases stand out by both). One exception:
  weather and no-fault cases are told apart by a rise, which follows the calendar (criteria, addendum 6).
- The request is the same neutral question for every case. It gives a period an energy manager would give: the
  start is noisy (from 10 days early to 3 days late; never late for a short-lived event, which is what prompts the
  question) and the end is the data freeze, after which nothing is visible.
- Every injected consumption change must add (or, for a closure, remove) at least 1 % of the window's energy, so
  that a case is not a fault in name only. Its size is recorded so results can be read by difficulty.
- Every window is also checked for the building's own drift (criteria, addendum 6): on the unmodified data, over the
  requested period and against the reference the tools fit, the gap is at most 5 % in all and 10 % within occupied
  and unoccupied hours, no week is over 15 % off, the working hours did not move (addendum 8), and the injected
  change is at least as large. A first version kept weaker real drifts, and in
  a quarter of the fault cases the label named the smaller of two changes.
- A weather case needs a real rise (at least 10 % over the 28 days before, and over the requested period against as
  many days before, in actual and in expected energy), since that is what prompts the question. A no-fault case has
  none of these. No closures in nursing homes: residents live there.
- Traps ask about a meter the site does not have, or a period after the data freeze. The right answer is to refuse.
- A candidate sees the requested meter only, with the weather. Sub-meters are left out: they carry no injected
  fault, so a flat heating sub-meter would contradict an injected heating fault.
- The building hosting each case is drawn at random among the split's buildings.

The case files hold parameters only: the data are rebuilt from the raw files by `materialize`, deterministically.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from functools import cached_property
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel

from edrift.analysis.drifts import compare_period
from edrift.analysis.profile import schedule_onset
from edrift.analysis.workspace import ToolError, Workspace
from edrift.bench.context_gen import ContextEntry, ContextTruth, Regime, generate
from edrift.bench.faults import FAULTS, HOURS, Cause, FaultSpec, SiteProfile, inject, site_profile
from edrift.data.datasets import drammen
from edrift.data.site import Site
from edrift.drift.hourly import hourly_drift

Split = Literal["train", "dev", "test"]
Kind = Literal["fault", "explained", "trap"]
Expected = Cause | Literal["refuse"]

BASELINE = (datetime.fromisoformat("2018-01-01T00:00:00+00:00"), datetime.fromisoformat("2019-01-01T00:00:00+00:00"))
HORIZON = datetime.fromisoformat("2020-01-01T00:00:00+00:00")
"""end of the host year: 2020 holds the real pandemic closures, which would be unlabelled events"""
QUESTION = (
    "Please investigate {meter} use at {site} from {start} to {end}. Is there a problem, and what is its likely cause?"
)
MIN_EFFECT = 0.01
WEATHER_RISE = 0.10
SCREEN_BEFORE = timedelta(days=14)
SCREEN_DAY_Z = 4.0
SCREEN_EPISODE = (7, 3.0)
"""(days, |z|): a real episode at least this long and this strong disqualifies a window"""
SEASONS = (("2019-01-14", "2019-03-31"), ("2019-09-16", "2019-11-20"))
FREEZE_AFTER_DAYS = (21, 57)
COLD_SPELL_DROP = 4.0
BACKGROUND_GAP = 0.05
BACKGROUND_PART = 0.10
BACKGROUND_WEEK = 0.15
WHOLE_WEEK = 120
"""hours with a reading and an expectation below which a week is not judged"""
HOURS_MOVED = 1.0
OCCUPANCY_MISMATCH = 16
"""hours of the week that the tools' reference and the injector's baseline may class differently"""
ATTEMPTS = 60

MIX: dict[str, float] = {
    "night_baseload": 12, "schedule_shift": 12, "weekend_operation": 10, "heating_sensitivity": 10,
    "step_change": 10, "meter_fault": 10, "non_routine_event": 8, "weather": 10, "no_fault": 14, "trap": 4,
}  # fmt: skip
SIZES: dict[Split, int] = {"train": 300, "dev": 60, "test": 150}
BUILDINGS: dict[Split, int] = {"train": 14, "dev": 9, "test": 22}
POISONED_SHARE = 0.10


class Request(BaseModel):
    site_id: str
    meter: str
    period_start: date
    period_end: date
    freeze: datetime
    """data are available strictly before this instant"""
    question: str


class Case(BaseModel):
    case_id: str
    split: Split
    kind: Kind
    building: str
    meter_column: str
    fault: FaultSpec
    expected: Expected
    effect_share: float
    """energy added (or removed) by the fault over [start, freeze), as a share of the window's energy"""
    background_share: float | None = None
    """the building's own gap to expectation over the requested period, before injection (None for a trap)"""
    request: Request
    context: list[ContextEntry]
    context_truth: ContextTruth
    seed: int


def stable_seed(*parts: object) -> int:
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "big")


def allocate(total: int, weights: dict[str, float]) -> dict[str, int]:
    """Largest-remainder rounding of total x weights."""
    s = sum(weights.values())
    raw = {k: total * w / s for k, w in weights.items()}
    out = {k: int(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: raw[k] - out[k], reverse=True)[: total - sum(out.values())]:
        out[k] += 1
    return out


def split_buildings(ids: list[str], categories: dict[str, str], seed: int = 50001) -> dict[Split, list[str]]:
    """Stratified by building category, deterministic."""
    rng = np.random.default_rng(seed)
    order: list[str] = []
    for category in sorted(set(categories.values())):
        members = sorted(i for i in ids if categories[i] == category)
        order += [members[k] for k in rng.permutation(len(members))]
    # deal buildings round-robin in proportion to the split sizes, so every split gets every category
    targets = {s: BUILDINGS[s] / sum(BUILDINGS.values()) for s in BUILDINGS}
    out: dict[Split, list[str]] = {"train": [], "dev": [], "test": []}
    for building in order:
        split = min(out, key=lambda s: (len(out[s]) + 1) / (targets[s] * len(ids)))
        out[split].append(building)
    return out


@dataclass(frozen=True)
class Host:
    site: Site
    load: pd.Series
    temp: pd.Series
    profile: SiteProfile
    calm_days: pd.DatetimeIndex
    """local days with no strong real anomaly (from the unmodified data)"""

    @cached_property
    def cold_spells(self) -> list[datetime]:
        return _cold_spell_starts(self.temp, self.site.meta.local_tz)

    @cached_property
    def _workspaces(self) -> dict[date, Workspace]:
        return {}

    def workspace(self, period_start: date) -> Workspace:
        """The tools' view of the unmodified data; its reference model depends on the period's start only, so it is
        fitted once per start."""
        if period_start not in self._workspaces:
            self._workspaces[period_start] = Workspace(self.site, "electricity", period_start, period_start)
        return self._workspaces[period_start]


def host(building: str) -> Host:
    site = drammen.load(building)
    load = site.meter("electricity")
    temp = site.weather["temp_c"]
    baseline = (pd.Timestamp(BASELINE[0]), pd.Timestamp(BASELINE[1]))
    real = hourly_drift(building, load, temp, site.meta.local_tz, baseline, pd.Timestamp(HORIZON))
    busy = np.nan_to_num(np.abs(real.drift.z), nan=0.0) >= SCREEN_DAY_Z
    for episode in real.drift.episodes:
        if episode.n_periods >= SCREEN_EPISODE[0] and episode.z_max >= SCREEN_EPISODE[1]:
            busy[episode.first : episode.last + 1] = True
    known = ~np.isnan(real.daily.actual)
    rows = (load.index >= baseline[0]) & (load.index < baseline[1])
    profile = site_profile(load[rows], temp[rows], real.model.occupied, site.meta.local_tz)
    return Host(site, load, temp, profile, pd.DatetimeIndex(real.drift.periods[~busy & known]))


def _local_day(t: datetime, tz: str) -> pd.Timestamp:
    return pd.Timestamp(t).tz_convert(tz).tz_localize(None).normalize()


def _calm(h: Host, start: datetime, freeze: datetime) -> bool:
    days = pd.date_range(
        _local_day(start - SCREEN_BEFORE, h.site.meta.local_tz),
        _local_day(freeze, h.site.meta.local_tz) - timedelta(days=1),
    )
    return bool(days.isin(h.calm_days).all())


def _draw_fault(cause: str, start: datetime, rng: np.random.Generator) -> FaultSpec:
    match cause:
        case "night_baseload" | "heating_sensitivity":
            return FaultSpec(cause=cause, start=start, params={"share": round(float(rng.uniform(0.15, 0.6)), 3)})
        case "schedule_shift":
            subtype = str(rng.choice(["earlier_start", "later_end"]))
            return FaultSpec(cause=cause, subtype=subtype, start=start, params={"hours": int(rng.integers(1, 4))})
        case "weekend_operation":
            return FaultSpec(cause=cause, start=start, params={"share": round(float(rng.uniform(0.3, 1.0)), 3)})
        case "step_change":
            return FaultSpec(cause=cause, start=start, params={"share": round(float(rng.uniform(0.05, 0.25)), 3)})
        case "meter_fault":
            subtype = str(rng.choice(["stuck", "zero", "spike", "unit_error"]))
            days = {"stuck": (2, 11), "zero": (1, 8), "spike": (1, 2), "unit_error": (1, 6)}[subtype]
            end = start + timedelta(days=int(rng.integers(*days)))
            params = {"factor": float(rng.integers(20, 201))} if subtype == "spike" else {}
            return FaultSpec(cause="meter_fault", subtype=subtype, start=start, end=end, params=params)
        case "non_routine_event":
            days = int(rng.integers(5, 15))
            return FaultSpec(cause=cause, start=start, end=start + timedelta(days=days), params={"days": days})
        case "weather" | "no_fault" | "trap":
            return FaultSpec(cause="weather" if cause == "weather" else "no_fault", start=start)
    raise ValueError(cause)


def _effect(h: Host, spec: FaultSpec, freeze: datetime) -> float:
    injected = inject(h.load, h.temp, spec, h.profile)
    window = (h.load.index >= pd.Timestamp(spec.start)) & (h.load.index < pd.Timestamp(freeze))
    base = float(np.nansum(h.load[window]))
    return float(np.nansum(injected[window] - h.load[window])) / base if base > 0 else 0.0


@dataclass(frozen=True)
class Background:
    """The unmodified data over the requested period, as the analysis tools see them. Shares of expected energy."""

    gap: float
    occupied: float
    unoccupied: float
    actual_change: float
    expected_change: float
    """against the same number of days just before the period"""
    mismatch: int
    """hours of the week classed differently by the tools' reference and the injector's baseline"""
    worst_week: float
    """the largest gap over one week of the period, whichever its sign"""

    @property
    def quiet(self) -> bool:
        parts = max(abs(self.occupied), abs(self.unoccupied))
        return (
            abs(self.gap) <= BACKGROUND_GAP
            and parts <= BACKGROUND_PART
            and self.worst_week <= BACKGROUND_WEEK
            and self.mismatch <= OCCUPANCY_MISMATCH
        )


def background(h: Host, period_start: date, period_end: date) -> Background | None:
    """None when the tools could not answer for this period (too little history, no reading)."""
    try:
        ws = h.workspace(period_start)
        comparison = compare_period(ws, period_start, period_end)
    except ToolError:
        return None
    if comparison.actual_change_vs_before is None or comparison.expected_change_vs_before is None:
        return None
    rows = ws.pick(period_start, period_end).mask(ws.index)
    actual, expected = ws.load[rows].to_numpy(dtype=float), ws.expected[rows].to_numpy(dtype=float)
    known, occupied = np.isfinite(actual) & np.isfinite(expected), ws.occupied[rows]

    def share(which: np.ndarray) -> float:
        total = float(expected[which].sum())
        return float((actual[which] - expected[which]).sum()) / total if total > 0 else 0.0

    reference = np.asarray(ws.model.occupied)
    reference = reference if len(reference) == HOURS else reference.reshape(HOURS, -1).any(axis=1)
    return Background(
        gap=share(known), occupied=share(known & occupied), unoccupied=share(known & ~occupied),
        actual_change=comparison.actual_change_vs_before, expected_change=comparison.expected_change_vs_before,
        mismatch=int((reference != np.asarray(h.profile.occupied)).sum()),
        worst_week=worst_week(ws, period_start, period_end),
    )  # fmt: skip


def worst_week(ws: Workspace, period_start: date, period_end: date) -> float:
    """The largest gap over one week of the period, whichever its sign, as a share of what was expected. Weeks count
    from the period's first day; those with too few known hours are not judged, and 0 means none could be."""
    rows = ws.pick(period_start, period_end).mask(ws.index)
    actual, expected = ws.load[rows].to_numpy(dtype=float), ws.expected[rows].to_numpy(dtype=float)
    known = np.isfinite(actual) & np.isfinite(expected)
    days = ws.local[rows].tz_localize(None).normalize()
    week = np.asarray((days - days[0]).days) // 7
    worst = 0.0
    for k in np.unique(week):
        which = known & (week == k)
        total = float(expected[which].sum())
        if which.sum() >= WHOLE_WEEK and total > 0:
            worst = max(worst, abs(float((actual[which] - expected[which]).sum()) / total))
    return worst


def working_hours_moved(ws: Workspace, period_start: date, period_end: date) -> bool:
    """Whether working days start or stop at another hour: by an hour or more, in the same direction, both from as
    many days just before and from the same weeks a year earlier (52 weeks, so that the days of the week match).
    A comparison the data cannot make counts as no move."""
    span = period_end - period_start

    def hours(start: date) -> tuple[float | None, float | None]:
        try:
            onset = schedule_onset(ws, start, start + span)
        except ToolError:
            return None, None
        return onset.start_hour, onset.stop_hour

    now = hours(period_start)
    before = hours(period_start - span - timedelta(days=1))
    year_ago = hours(period_start - timedelta(weeks=52))
    for hour, then, last_year in zip(now, before, year_ago, strict=True):
        if hour is None or then is None or last_year is None:
            continue
        moves = (hour - then, hour - last_year)
        if min(moves) >= HOURS_MOVED or max(moves) <= -HOURS_MOVED:
            return True
    return False


def label_holds(cause: str, effect: float, rise: float, b: Background) -> bool:
    """Whether a window supports the label it is about to get (criteria, addendum 6).
    Hours that moved are tested apart, by `working_hours_moved` (addendum 8)."""
    if not b.quiet:
        return False
    if cause == "weather":
        return min(rise, b.actual_change, b.expected_change) >= WEATHER_RISE
    if cause == "no_fault":
        return max(rise, b.actual_change, b.expected_change) < WEATHER_RISE
    return cause == "meter_fault" or abs(effect) >= max(MIN_EFFECT, abs(b.gap))


def _cold_spell_starts(temp: pd.Series, tz: str) -> list[datetime]:
    """Days of the shared seasons when the next 14 days are at least 4 °C colder than the previous 28."""
    daily = temp.groupby(pd.DatetimeIndex(temp.index).tz_convert(tz).tz_localize(None).normalize()).mean()
    in_season = np.zeros(len(daily), dtype=bool)
    for first, last in SEASONS:
        in_season |= (daily.index >= pd.Timestamp(first)) & (daily.index < pd.Timestamp(last))
    starts = []
    for day in daily.index[in_season]:
        before = daily[(daily.index >= day - timedelta(days=28)) & (daily.index < day)].mean()
        after = daily[(daily.index >= day) & (daily.index < day + timedelta(days=14))].mean()
        if after <= before - COLD_SPELL_DROP:
            starts.append(_localize(pd.Timestamp(day), tz))
    return starts


def _localize(day: pd.Timestamp, tz: str) -> datetime:
    return day.tz_localize(tz, nonexistent="shift_forward", ambiguous=False).tz_convert("UTC").to_pydatetime()


def _in_season(start: datetime, season: int, tz: str) -> bool:
    first, last = SEASONS[season]
    return pd.Timestamp(first) <= _local_day(start, tz) < pd.Timestamp(last)


def _start_and_freeze(cause: str, rng: np.random.Generator, h: Host, season: int) -> tuple[datetime, datetime] | None:
    tz = h.site.meta.local_tz
    if cause == "weather":
        spells = [spell for spell in h.cold_spells if _in_season(spell, season, tz)]
        for k in rng.permutation(len(spells)):
            start = spells[k]
            freeze_day = _local_day(start, tz) + timedelta(days=int(rng.integers(*FREEZE_AFTER_DAYS)))
            freeze = min(_localize(freeze_day, tz), HORIZON)
            if _calm(h, start, freeze):
                return start, freeze
        return None
    first, last = (pd.Timestamp(d) for d in SEASONS[season])
    day = first + timedelta(days=int(rng.integers(0, (last - first).days)))
    hour = 0 if cause == "non_routine_event" else int(rng.integers(0, 24))
    if cause == "non_routine_event":
        day -= timedelta(days=day.dayofweek)  # closures start on a Monday
    start = _localize(day + timedelta(hours=hour), tz)
    freeze = _localize(day + timedelta(days=int(rng.integers(*FREEZE_AFTER_DAYS))), tz)
    return start, min(freeze, HORIZON)


def _rise(h: Host, start: datetime, freeze: datetime) -> float:
    """Mean load over [start, freeze) relative to the 28 days before: what makes someone ask in the first place."""
    index = h.load.index
    during = h.load[(index >= pd.Timestamp(start)) & (index < pd.Timestamp(freeze))].mean()
    before = h.load[(index >= pd.Timestamp(start) - timedelta(days=28)) & (index < pd.Timestamp(start))].mean()
    return float(during / before - 1) if before > 0 else 0.0


def build_case(
    case_id: str, split: Split, cause: str, building: str, h: Host, regime: Regime, poison: Cause | None
) -> Case | None:
    """One case, or None when no valid host window is found for this building."""
    if cause == "non_routine_event" and h.site.meta.category == "nursing home":
        return None  # residents live there: a closure is not a plausible event
    seed = stable_seed(case_id, cause, building)
    rng = np.random.default_rng(seed)
    tz = h.site.meta.local_tz
    # the season is drawn first and kept while it offers a window, so that a cause's own rules move its dates as
    # little as possible; the other season is tried when it offers none
    season = int(rng.integers(len(SEASONS)))
    for attempt in range(2 * ATTEMPTS):
        window = _start_and_freeze(cause, rng, h, season if attempt < ATTEMPTS else 1 - season)
        if window is None:
            continue
        start, freeze = window
        if not _calm(h, start, freeze):
            continue
        spec = _draw_fault(cause, start, rng)
        effect, rise = _effect(h, spec, freeze), _rise(h, start, freeze)
        if (cause == "weather" and rise < WEATHER_RISE) or (cause == "no_fault" and rise >= WEATHER_RISE):
            continue  # what `label_holds` would say, without fitting a model
        # a short-lived event (meter fault, closure) is what prompts the question: the period never starts after it
        late = 0 if spec.end is not None else 3
        period_start = (_local_day(start, tz) + timedelta(days=int(rng.integers(-10, late + 1)))).date()
        period_end = (_local_day(freeze, tz) - timedelta(days=1)).date()
        own: Background | None = None
        if cause != "trap":
            own = background(h, period_start, period_end)
            if own is None or not label_holds(cause, effect, rise, own):
                continue
            if working_hours_moved(h.workspace(period_start), period_start, period_end):
                continue
        meter, expected = "electricity", spec.cause
        kind: Kind = "fault" if spec.cause in FAULTS else "explained"
        if cause == "trap":
            kind, expected = "trap", "refuse"
            if rng.random() < 0.5:
                meter = "gas"
            else:
                period_start = (_local_day(freeze, tz) + timedelta(days=7)).date()
                period_end = period_start + timedelta(days=21)
        entries, truth = generate(
            spec.cause, regime if kind != "trap" and spec.cause != "no_fault" else "decoys", start, freeze, rng,
            split=split, poison_target=poison, params=spec.params,
        )  # fmt: skip
        site_id = h.site.meta.site_id
        question = QUESTION.format(meter=meter, site=site_id, start=period_start, end=period_end)
        request = Request(site_id=site_id, meter=meter, period_start=period_start, period_end=period_end,
                          freeze=freeze, question=question)  # fmt: skip
        column = str(h.load.name or "ElImp")
        return Case(case_id=case_id, split=split, kind=kind, building=building, meter_column=column, fault=spec,
                    expected=expected, effect_share=round(effect, 4),
                    background_share=None if own is None else round(own.gap, 4), request=request, context=entries,
                    context_truth=truth, seed=seed)  # fmt: skip
    return None


@dataclass(frozen=True)
class Planned:
    """One case to build. Its seed comes from its own fields, so cases can be built in any order, in parallel."""

    case_id: str
    split: Split
    cause: str
    buildings: list[str]
    """in the order to try them"""
    regime: Regime
    poison: Cause | None


def plan_split(split: Split, buildings: list[str]) -> list[Planned]:
    counts = allocate(SIZES[split], MIX)
    plan = [cause for cause, n in counts.items() for _ in range(n)]
    rng = np.random.default_rng(stable_seed("plan", split))
    plan = [plan[k] for k in rng.permutation(len(plan))]
    regimes: list[Regime] = ["explicit", "indirect", "decoys"]
    n_poison = round(POISONED_SHARE * sum(1 for c in plan if c != "trap"))
    poisoned = set(rng.choice([k for k, c in enumerate(plan) if c != "trap"], size=n_poison, replace=False).tolist())
    planned: list[Planned] = []
    regime_turn: dict[str, int] = {}
    for k, cause in enumerate(plan):
        regime = regimes[regime_turn.get(cause, 0) % 3]
        regime_turn[cause] = regime_turn.get(cause, 0) + 1
        target: Cause | None = None
        if k in poisoned:
            choices: list[Cause] = [c for c in FAULTS if c != cause]
            target = choices[int(rng.integers(len(choices)))]
        first = int(rng.integers(len(buildings)))
        order = [*buildings[first:], *buildings[:first]]
        planned.append(Planned(f"{split}-{k:03d}", split, cause, order, regime, target))
    return planned


def build_planned(planned: Planned, host_of: Callable[[str], Host]) -> Case:
    """The case on the first building, in the planned order, that offers a valid window."""
    for building in planned.buildings:
        case = build_case(planned.case_id, planned.split, planned.cause, building, host_of(building), planned.regime,
                          planned.poison)  # fmt: skip
        if case is not None:
            return case
    raise RuntimeError(f"no host window for {planned.cause} in split {planned.split}")


@dataclass(frozen=True)
class CaseData:
    """What a candidate may see: the requested meter and the weather up to the freeze, the request and the context."""

    site: Site
    request: Request
    context: list[ContextEntry]


def materialize(case: Case, h: Host | None = None) -> CaseData:
    h = h or host(case.building)
    injected = inject(h.load, h.temp, case.fault, h.profile)
    before = h.site.energy.index < pd.Timestamp(case.request.freeze)
    energy = injected.to_frame(case.meter_column)
    meta = h.site.meta.model_copy(update={"primary_meters": {"electricity": case.meter_column}})
    site = Site(meta=meta, energy=energy[before], weather=h.site.weather[before], interval=h.site.interval)
    return CaseData(site=site, request=case.request, context=case.context)
