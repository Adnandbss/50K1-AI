"""Which requested periods the daily detector flags: the alerts an energy manager would have to sort."""

from __future__ import annotations

import pandas as pd

from edrift.bench.cases import BASELINE, Case, CaseData
from edrift.drift.hourly import hourly_drift


def detector_flags(case: Case, data: CaseData) -> bool:
    """An episode of the daily detector, run on what a candidate sees, reaches into the requested period."""
    baseline = (pd.Timestamp(BASELINE[0]), pd.Timestamp(BASELINE[1]))
    load, meta = data.site.meter("electricity"), data.site.meta
    drift = hourly_drift(case.case_id, load, data.site.weather["temp_c"], meta.local_tz, baseline).drift
    return any(e.end >= pd.Timestamp(case.request.period_start) for e in drift.episodes)
