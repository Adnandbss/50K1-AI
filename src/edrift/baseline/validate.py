"""Goodness of fit of a baseline, and named acceptance criteria with their sources.

CV(RMSE) = sqrt(sum(e²) / (n - p)) / mean(y)       NMBE = sum(e) / ((n - p) * mean(y))       e = y - prediction

Criteria, as their sources state them:
- ASHRAE Guideline 14-2002 asks a whole-building regression baseline for a CV(RMSE) of at most 20 % (energy use)
  when savings are reported over less than 12 months, 25 % over 12 to 60 months and 30 % beyond (clause 5.3.2.1),
  and a net determination bias of at most 0.005 % (clause 5.2.10). It names no data resolution. The 2014 edition
  was not checked.
- LBNL's draft guidance on meter-based IPMVP Option C savings claims (2019) suggests R² > 0.7, CV(RMSE) < 25 % and
  NMBE < 0.5 %, as its own values.
- The often-quoted 30 % / ±10 % (hourly) and 15 % / ±5 % (monthly) are Guideline 14's criteria for *calibrated
  simulation* models, not for regression baselines. They are kept here only as a labelled yardstick.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Criteria:
    name: str
    source: str
    cv_rmse_max: float
    nmbe_max: float
    r2_min: float | None = None


G14_SOURCE = "ASHRAE Guideline 14-2002, clauses 5.3.2.1 and 5.2.10"
G14_REGRESSION = {
    "under 12 months": Criteria("G14 whole building, reporting < 12 months", G14_SOURCE, 0.20, 0.00005),
    "12 to 60 months": Criteria("G14 whole building, reporting 12-60 months", G14_SOURCE, 0.25, 0.00005),
    "over 60 months": Criteria("G14 whole building, reporting > 60 months", G14_SOURCE, 0.30, 0.00005),
}
LBNL_OPTION_C = Criteria(
    "LBNL Option C guidance", "LBNL draft guidance on meter-based IPMVP Option C savings claims, 2019", 0.25, 0.005, 0.7
)
G14_CALIBRATED_SIMULATION_HOURLY = Criteria(
    "G14 calibrated simulation, hourly (yardstick only)", "ASHRAE Guideline 14-2002, Table 5-2 note 2", 0.30, 0.10
)


@dataclass(frozen=True)
class FitMetrics:
    n: int
    n_params: int
    cv_rmse: float
    nmbe: float
    r2: float

    def meets(self, criteria: Criteria) -> bool:
        return (
            self.cv_rmse <= criteria.cv_rmse_max
            and abs(self.nmbe) <= criteria.nmbe_max
            and (criteria.r2_min is None or self.r2 > criteria.r2_min)
        )

    def verdict(self, criteria: Criteria) -> str:
        r2 = f", R² {self.r2:.2f} (min {criteria.r2_min})" if criteria.r2_min is not None else ""
        return (
            f"CV(RMSE) {self.cv_rmse:.1%} (max {criteria.cv_rmse_max:.0%}), "
            f"NMBE {self.nmbe:+.3%} (max ±{criteria.nmbe_max:.3%}){r2}: "
            f"{'meets' if self.meets(criteria) else 'fails'} {criteria.name} [{criteria.source}]"
        )


def fit_metrics(actual: np.ndarray, predicted: np.ndarray, n_params: int) -> FitMetrics:
    """Rows where either value is missing are ignored. Use n_params = 0 for data the model has not seen."""
    a = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)
    both = ~np.isnan(a) & ~np.isnan(p)
    a, p = a[both], p[both]
    n = len(a)
    dof = n - n_params
    if n == 0 or dof <= 0:
        raise ValueError(f"not enough points ({n}) for {n_params} parameters")
    mean = float(a.mean())
    if mean <= 0:
        raise ValueError("mean consumption is not positive: relative metrics are undefined (net export meter?)")
    e = a - p
    sst = float(((a - mean) ** 2).sum())
    return FitMetrics(
        n=n,
        n_params=n_params,
        cv_rmse=float(np.sqrt((e**2).sum() / dof)) / mean,
        nmbe=float(e.sum()) / (dof * mean),
        r2=1 - float((e**2).sum()) / sst if sst > 0 else 0.0,
    )
