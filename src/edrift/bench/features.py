"""The analysis tools' measures for a case, as one flat vector: what C1 (rules) and C2 (gradient boosting) see.

These candidates see the meter data only, through the same tools the agent calls, over the requested period. A
request the tools refuse (a meter the site does not have, a period after the data) gives `refused = 1` and no
measures. Shares are relative to the expected load so that buildings of different sizes compare.

The last two measures come from the label rules, not from a tool (criteria, addenda 8 and 9), and are taken on the data
the candidates see. `hours_moved` also reads the weeks just before the period and the same weeks a year earlier; it
is 0 when those cannot be compared. C2 reads both measures; C1's rules do not.
"""

from __future__ import annotations

import numpy as np

from edrift.analysis.drifts import compare_period, list_drifts
from edrift.analysis.meter import meter_checks
from edrift.analysis.profile import gap_by_hour, night_baseload, schedule_onset, weekday_weekend
from edrift.analysis.weather import weather_sensitivity
from edrift.analysis.workspace import ToolError, Workspace
from edrift.bench.cases import CaseData, working_hours_moved, worst_week

NAMES = (
    "refused", "gap_share", "days_above", "days_below", "share_days_above", "actual_change", "expected_change",
    "share_occupied", "share_working", "gap_occupied_rel", "gap_unoccupied_rel", "base_change", "start_shift",
    "stop_shift", "weekend_ratio_change", "slope_share", "slope_share_se", "slope_minus_gap_z", "temp_drop",
    "missing_share", "stuck", "zero_run", "spike", "negative", "days_far_off", "longest_run_h", "episodes", "z_max",
    "readings_far_above", "unoccupied_gap_share", "relative_gap_t", "hours_moved", "worst_week",
)  # fmt: skip


def _f(x: float | int | None) -> float:
    return float("nan") if x is None else float(x)


def features(data: CaseData) -> dict[str, float]:
    out: dict[str, float] = {name: float("nan") for name in NAMES}
    r = data.request
    try:
        ws = Workspace(data.site, r.meter, r.period_start, r.period_end)
        comparison = compare_period(ws)
    except ToolError:
        return {**out, "refused": 1.0}
    out["refused"] = 0.0
    mean_expected = float(ws.expected[ws.period.mask(ws.index)].mean())
    gaps, base, schedule = gap_by_hour(ws), night_baseload(ws), schedule_onset(ws)
    split, weather, meter = weekday_weekend(ws), weather_sensitivity(ws), meter_checks(ws)
    period_start = ws.period.start.tz_convert(ws.tz).date()
    episodes = [e for e in list_drifts(ws).episodes if e.end >= period_start]
    out.update({
        "gap_share": _f(comparison.gap_share), "days_above": comparison.days_above,
        "days_below": comparison.days_below,
        "share_days_above": comparison.days_above / comparison.days_compared if comparison.days_compared else np.nan,
        "actual_change": _f(comparison.actual_change_vs_before),
        "expected_change": _f(comparison.expected_change_vs_before),
        "share_occupied": _f(gaps.share_in_occupied_hours), "share_working": _f(gaps.share_on_working_days),
        "gap_occupied_rel": _f(gaps.gap_per_hour_occupied) / mean_expected if mean_expected else np.nan,
        "gap_unoccupied_rel": _f(gaps.gap_per_hour_unoccupied) / mean_expected if mean_expected else np.nan,
        "base_change": _f(base.change_vs_reference), "start_shift": _f(schedule.start_shift_hours),
        "stop_shift": _f(schedule.stop_shift_hours),
        "weekend_ratio_change": _f(split.weekend_to_working_ratio) - _f(split.reference_weekend_to_working_ratio),
        "slope_share": _f(weather.slope_share), "slope_share_se": _f(weather.slope_share_standard_error),
        "slope_minus_gap_z": (_f(weather.slope_share) - _f(weather.gap_share)) / _f(weather.slope_share_standard_error)
        if weather.slope_share_standard_error else np.nan,
        "temp_drop": _f(weather.mean_temp_c_before) - _f(weather.mean_temp_c),
        "missing_share": _f(meter.missing_share), "days_far_off": meter.days_far_off_reference,
        "longest_run_h": meter.longest_identical_run_hours, "episodes": len(episodes),
        "z_max": max((e.z_max or 0.0 for e in episodes), default=0.0),
        "readings_far_above": meter.readings_far_above_reference,
        "unoccupied_gap_share": _f(base.unoccupied_gap_share),
        "relative_gap_t": _f(weather.relative_gap_vs_cold.value) / _f(weather.relative_gap_vs_cold.standard_error)
        if weather.relative_gap_vs_cold.standard_error else np.nan,
        "hours_moved": float(working_hours_moved(ws, r.period_start, r.period_end)),
        "worst_week": worst_week(ws, r.period_start, r.period_end),
    })  # fmt: skip
    out.update({k: float(v) for k, v in meter.counts.items() if k in out})
    return out
