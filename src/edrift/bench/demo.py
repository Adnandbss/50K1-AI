"""What the public demo page may show: five recorded investigations, their readings, the answers on the 60 dev cases.

A trace holds much more than the page needs: the system prompt, the model's notes, request ids. Nothing is copied
because it was there: the fields taken are named below, and a check result with a field nobody listed, at any depth,
stops the export. The hourly readings of the five cases come from the public Drammen set (CC BY 4.0), with the
benchmark's faults added; the owner decided on 2026-12-24 that the page may publish them.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from edrift.agent.report import corpus, numbers_in, traced
from edrift.analysis.workspace import Workspace
from edrift.bench.answer import Answer
from edrift.bench.cases import Case, host, materialize
from edrift.bench.failures import last_report
from edrift.bench.measures import LOCAL
from edrift.bench.score import Interval, cluster_bootstrap, paired_difference

CASES = {
    "weekends": "dev-030",
    "closure": "dev-016",
    "orders": "dev-010",
    "missed": "dev-014",
    "refusal": "dev-050",
}
"""address on the page: benchmark case"""

KINDS = {"working_day": "w", "saturday": "s", "sunday_holiday": "h"}
"""day type: its letter in the file of readings"""

DROPPED = frozenset({"attributes"})
"""fields known, and left out of the page"""
SHOWN: dict[str, frozenset[str]] = {
    "read_metadata": frozenset(
        [
            "site_id",
            "category",
            "floor_area_m2",
            "year_built",
            "notes",
            "meters",
            "data_from",
            "data_until",
            "reference_period",
            "investigated_period",
        ]
    ),
    "compare_period": frozenset(
        [
            "period",
            "days_compared",
            "actual_kwh",
            "expected_kwh",
            "gap_kwh",
            "gap_share",
            "days_above",
            "days_below",
            "mean_temp_c",
            "overlaps_reference",
            "before",
            "actual_change_vs_before",
            "expected_change_vs_before",
        ]
    ),
    "list_drifts": frozenset(
        [
            "reference_period",
            "daily_error",
            "episodes",
            "rule",
        ]
    ),
    "weekday_weekend": frozenset(
        [
            "period",
            "by_day_type",
            "weekend_to_working_ratio",
            "reference_weekend_to_working_ratio",
        ]
    ),
    "gap_by_hour": frozenset(
        [
            "period",
            "total_gap_kwh",
            "share_in_occupied_hours",
            "gap_kwh_occupied",
            "gap_kwh_unoccupied",
            "overlaps_reference",
            "share_on_working_days",
            "occupied_hours_per_week",
            "gap_per_hour_occupied",
            "gap_per_hour_unoccupied",
            "largest",
            "by_day_type",
        ]
    ),
    "meter_checks": frozenset(
        [
            "period",
            "missing_share",
            "issues",
            "counts",
            "days_far_off_reference",
            "longest_identical_run_hours",
            "readings_far_above_reference",
        ]
    ),
    "read_context": frozenset(
        [
            "entries",
            "total_documents",
            "note",
        ]
    ),
    "night_baseload": frozenset(
        [
            "period",
            "base_kwh_per_hour",
            "reference_base_kwh_per_hour",
            "expected_base_kwh_per_hour",
            "change_vs_reference",
            "unoccupied_mean_actual",
            "unoccupied_mean_expected",
            "unoccupied_gap_share",
        ]
    ),
    "weather_sensitivity": frozenset(
        [
            "period",
            "mean_temp_c",
            "mean_temp_c_before",
            "reference_slope",
            "period_slope",
            "gap_vs_cold",
            "relative_gap_vs_cold",
            "gap_share",
            "slope_share",
            "slope_share_standard_error",
        ]
    ),
    "schedule_onset": frozenset(
        [
            "period",
            "working_days",
            "start_hour",
            "stop_hour",
            "reference_start_hour",
            "reference_stop_hour",
            "start_shift_hours",
            "stop_shift_hours",
        ]
    ),
}

INNER = frozenset(
    [
        "actual_kwh_per_day",
        "date",
        "day_type",
        "days",
        "direction",
        "end",
        "expected_kwh_per_day",
        "gap",
        "gap_kwh",
        "gap_share",
        "hour",
        "mean_gap_kwh",
        "negative",
        "reference_kwh_per_day",
        "saturday",
        "score",
        "source",
        "spike",
        "standard_error",
        "start",
        "still_running",
        "stuck",
        "sunday_holiday",
        "text",
        "value",
        "working_day",
        "z_max",
        "zero_run",
    ]
)
"""fields allowed inside those, in episodes, notes or counts"""


def _inner(value: Any) -> set[str]:
    """Every field name below the first level of a result."""
    if isinstance(value, Mapping):
        return set(value).union(*(_inner(v) for v in value.values()))
    return set().union(*(_inner(v) for v in value)) if isinstance(value, list) else set()


def shown(tool: str, result: Mapping[str, Any]) -> dict[str, Any]:
    """The fields of a check result the page may show. An error comes as its message alone."""
    if tool not in SHOWN:
        raise ValueError(f"no list of fields for the check {tool}")
    allowed = SHOWN[tool] if "error" not in result else frozenset({"error"})
    if unknown := set(result) - allowed - DROPPED:
        raise ValueError(f"{tool} returned fields nobody listed: {', '.join(sorted(unknown))}")
    kept = {k: v for k, v in result.items() if k in allowed}
    if unknown := set().union(*(_inner(v) for v in kept.values())) - INNER:
        raise ValueError(f"{tool} returned inner fields nobody listed: {', '.join(sorted(unknown))}")
    return kept


def investigation(case: Case, events: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """One recorded investigation: the question, the checks, the report as written, and what was true."""
    report = last_report(events)
    if report is None:
        raise ValueError(f"{case.case_id}: the trace holds no report")
    start, end = datetime.fromisoformat(events[0]["at"]), events[-1]
    if end["event"] != "end":
        raise ValueError(f"{case.case_id}: the trace is not finished")
    request, fault = case.request, case.fault
    added = case.expected not in (
        "weather",
        "no_fault",
        "refuse",
    )  # else the case file holds a date nothing happened on
    tools = [e for e in events if e["event"] == "tool"]
    refs = {e.get("ref"): n for n, e in enumerate(tools, 1)}
    cited = {e["ref"] for h in report["hypotheses"] + report["rejected"] for e in h.get("evidence", [])}
    return {
        "case_id": case.case_id,
        "question": request.question,
        "period": [str(request.period_start), str(request.period_end)],
        "seconds": round(end["seconds"], 2),
        "usd": round(end["usd"], 4),
        "checks": [
            {
                "tool": e["name"],
                "input": {k: e["input"][k] for k in ("start", "end") if k in e["input"]},
                "ok": e["ok"],
                "turn": e["turn"],
                "t": round((datetime.fromisoformat(e["at"]) - start).total_seconds()),
                "result": shown(e["name"], e["result"]),
            }
            for e in tools
        ],
        "cited": sorted(refs[r] for r in cited),
        "report": {
            "status": report["status"],
            "summary": report["summary"],
            "hypotheses": [{"cause": h["cause"], "confidence": h["confidence"]} for h in report["hypotheses"]],
            "rejected": [{"cause": h["cause"], "reason": h["reason"]} for h in report["rejected"]],
            "site_checks": report["site_checks"],
        },
        "truth": {
            "expected": case.expected,
            "start": str(fault.start.astimezone(ZoneInfo(LOCAL)).date()) if added else None,
            "last_day": str((fault.end - timedelta(seconds=1)).astimezone(ZoneInfo(LOCAL)).date())
            if added and fault.end
            else None,
            "share": fault.params.get("share"),
            "background_share": case.background_share,
        },
    }


def _tenths(values: pd.Series) -> list[int | None]:
    """Whole tenths, to one decimal like the page shows; None where nothing was recorded."""
    return [None if pd.isna(v) else round(round(float(v), 1) * 10) for v in values]


def pack(hours: pd.DataFrame, period_start: str) -> dict[str, Any]:
    """Hours of whole local days, as short lists: the page needs 24 slots a day whatever the clock change does.

    `hours` has one row an hour: local time `t`, `load`, `expected`, `temp`, `kind`. The hour that comes twice in autumn
    keeps its second reading, the one skipped in spring is None. The expected use is given in the period only.
    """
    day, hour = hours["t"].dt.date, hours["t"].dt.hour
    grid = pd.MultiIndex.from_product([pd.date_range(day.min(), day.max(), freq="D").date, range(24)])
    slots = hours.set_index([day, hour]).loc[lambda d: ~d.index.duplicated(keep="last")].reindex(grid)
    days = [str(d.date()) for d in pd.date_range(day.min(), day.max(), freq="D")]
    first = days.index(period_start)
    kinds = hours.groupby(day)["kind"].first()
    if len(kinds) != len(days):
        raise ValueError("a day has no reading slot at all")
    temps = hours.groupby(day)["temp"].mean().iloc[first:]
    return {
        "start": days[0],
        "period_from": first,
        "kinds": "".join(KINDS[k] for k in kinds),
        "kwh_tenths": _tenths(slots["load"]),
        "expected_tenths": _tenths(slots["expected"].iloc[first * 24 :]),
        "temp_c": [None if pd.isna(v) else round(float(v), 1) for v in temps],
    }


def readings(case: Case) -> dict[str, Any]:
    """The 52 weeks that end with the investigated period, as the agent's checks saw them."""
    request = case.request
    ws = Workspace(materialize(case).site, "electricity", request.period_start, request.period_end)
    inside = (ws.index >= ws.period.end - timedelta(days=364)) & (ws.index < ws.period.end)
    hours = pd.DataFrame(
        {
            "t": ws.local[inside],
            "load": ws.load[inside].to_numpy(),
            "expected": ws.expected[inside].to_numpy(),
            "temp": ws.temp[inside].to_numpy(),
            "kind": ws.day_type[inside],
        }
    )
    return pack(hours, str(request.period_start))


def exam(
    cases: Mapping[str, Case], answers: Mapping[str, Sequence[Answer]], scores: Mapping[str, pd.DataFrame]
) -> list[dict[str, Any]]:
    """Every dev case: the kind of building, the true cause, and what each method said first."""
    said = {n: {a.case_id: a.top or a.status for a in v} for n, v in answers.items()}
    marks = {n: s.set_index("case_id") for n, s in scores.items()}

    def reply(method: str, case_id: str) -> dict[str, Any]:
        mark = marks[method].loc[case_id].to_dict()
        alarm = None if pd.isna(mark["false_cause"]) else bool(mark["false_cause"])
        return {"said": said[method].get(case_id), "right": bool(mark["top1"]), "false_alarm": alarm}

    return [
        {
            "case_id": i,
            "category": host(c.building).site.meta.category,
            "truth": c.expected,
            "replies": [reply(m, i) for m in answers],
        }
        for i, c in cases.items()
    ]


def _bounds(v: Interval) -> dict[str, float]:
    return {"estimate": round(v.estimate, 4), "low": round(v.low, 4), "high": round(v.high, 4)}


def results(scores: Mapping[str, pd.DataFrame], agent: str, best_other: str) -> dict[str, Any]:
    """The results table: right answers and false alarms as counts, with the intervals of the benchmark."""

    def row(name: str, s: pd.DataFrame) -> dict[str, Any]:
        quiet = s["false_cause"].dropna().astype(bool)
        return {
            "method": name,
            "cases": len(s),
            "right": int(s["top1"].sum()),
            "interval": _bounds(cluster_bootstrap(s, lambda d: float(d["top1"].astype(float).mean()))),
            "quiet_cases": len(quiet),
            "false_alarms": int(quiet.sum()),
        }

    return {
        "split": "dev",
        "buildings": int(scores[agent]["building"].nunique()),
        "methods": [row(n, s) for n, s in scores.items()],
        "agent_minus_best_other": _bounds(paired_difference(scores[agent], scores[best_other], "top1")),
        "agent_median_seconds": round(float(scores[agent]["latency_s"].median()), 1),
        "agent_mean_usd": round(float(scores[agent]["cost_usd"].mean()), 4),
    }


_WRITTEN: tuple[Callable[[float], str], ...] = (
    lambda v: f"{v:.0f}",
    lambda v: f"{v:.1f}",
    lambda v: f"{v:.2f}",
    lambda v: f"{v:,.0f}",
    lambda v: f"{v:,.1f}",
    lambda v: f"{v:.0f} %",
    lambda v: f"{v:.1f}%",
    lambda v: f"{v:.0f} per cent",
    lambda v: f"{v / 1000:.2f} MWh",
    lambda v: f"{v:.1f}".replace(".", ","),
    lambda v: f"{int(v) % 24:02d}:{int(v * 7) % 60:02d}",
    lambda v: f"{int(v) % 12 + 1} pm",
    lambda v: f"{int(v) % 12 + 1}:30 am",
    lambda v: f"2019-{int(v) % 12 + 1:02d}-{int(v) % 28 + 1:02d}",
    lambda v: f"2019-{int(v) % 12 + 1:02d}-{int(v) % 28 + 1:02d} 0{int(v) % 9}:15",
    lambda v: f"r{int(v) % 12}",
    lambda v: f"{int(v)} m2",
    lambda v: f"{int(v)}.{int(v * 3) % 1000}.{int(v) % 1000:03d}",
    lambda v: f".{int(v) % 99}",
    lambda v: f"{round(v, -1):.0f}",
    lambda v: f"{round(v, -2):,.0f}",
    lambda v: f"{round(v, -3):,.0f}",
    lambda v: f"Q{int(v) % 4 + 1}",
    lambda v: "CO2",
    lambda v: "24 hours a day",
    lambda v: "7 days a week",
    lambda v: "12 kWh/m2",
    lambda v: "below 15 °C",
    lambda v: "ISO 50001",
    lambda v: "ISO50001",
    lambda v: f"{v:.0f} pp",
    lambda v: f"{v:.1f} percentage points",
    lambda v: f"{v:.0f} ％",
    lambda v: f"d{int(v) % 12}",
    lambda v: "24:15",
    lambda v: "24:00",
    lambda v: "0",
    lambda v: f"{int(v) % 9 + 1}:00",
    lambda v: f"{int(v)}2019-01-15",
    lambda v: "24/7",
)
"""the ways a report may write a figure, and the ones the rule must leave alone"""


def rule_examples(investigations: Mapping[str, dict[str, Any]], per_case: int) -> list[list[Any]]:
    """Sentences, and what the figure rule says of each figure in them.

    The page runs its own copy of the rule, in TypeScript. Its tests replay these examples, to keep the two alike.
    """

    def near(value: float, by: float) -> float:
        """A number with one or two digits then zeros, about `by` times the value."""
        return round(value * by, 1 - len(str(int(value * by))))

    rnd, out = random.Random(50001), []
    for address, d in investigations.items():
        checks, cited = [c["result"] for c in d["checks"]], d["cited"]
        known = corpus([r for n, r in enumerate(checks, 1) if not cited or n in cited], d["question"])
        names = {f"r{n}" for n in range(1, len(checks) + 1)}
        report = d["report"]
        sentences = [
            report["summary"],
            *(r["reason"] for r in report["rejected"]),
            *report["site_checks"],
            d["question"],
        ]
        for _ in range(per_case):
            real = rnd.choice(known).value * rnd.choice([1, 1, 1, 100, 1.03, 0.5])
            a, b = real if rnd.random() < 0.8 else rnd.uniform(0, 9000), rnd.uniform(0, 120)
            x, y, z = (rnd.choice(_WRITTEN)(v) for v in (a, b, a))
            sentences.append(f"Use rose by {x} and {y}, against {z}.")
        # every kind of field that may be written as a percentage, whatever the draw above picked
        shares = sorted({k.value for k in known if k.relative})
        sentences += [f"A share of {100 * v:.1f} %, or {105 * v:.0f} %." for v in shares]
        # whole numbers just inside and just outside the margin the rule leaves around round ones
        plain = sorted({k.value for k in known if not k.relative and not k.clock and k.value >= 10})
        sentences += [
            f"Between {near(v, 0.95):.0f} and {near(v, 1.06):.0f} kWh." for v in plain[:: max(1, len(plain) // 40)]
        ]
        for s in sentences:
            out.append([address, s, [[c.text, round(c.value, 6), traced(c, known)] for c in numbers_in(s, names)]])
    return out
