"""Goodness of fit of a baseline, with the acceptance thresholds of ASHRAE Guideline 14.

CV(RMSE) = sqrt(sum(e²) / (n - p)) / mean(y)       NMBE = sum(e) / ((n - p) * mean(y))       e = y - prediction

Guideline 14 accepts a whole-building baseline at CV(RMSE) <= 30 % and |NMBE| <= 10 % on hourly data, and at
15 % / 5 % on monthly data. Measured on the fitting data these say how well the model describes the past; measured on
data it has not seen (`holdout`) they say how far a reference can be trusted, which is what drift detection needs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

Resolution = Literal["hourly", "daily", "monthly"]
THRESHOLDS: dict[Resolution, tuple[float, float]] = {
    "hourly": (0.30, 0.10),
    "daily": (0.25, 0.10),  # not in Guideline 14; the usual daily value in M&V practice (e.g. CalTRACK daily)
    "monthly": (0.15, 0.05),
}


@dataclass(frozen=True)
class FitMetrics:
    n: int
    n_params: int
    cv_rmse: float
    nmbe: float
    r2: float
    resolution: Resolution

    @property
    def passes(self) -> bool:
        cv_max, nmbe_max = THRESHOLDS[self.resolution]
        return self.cv_rmse <= cv_max and abs(self.nmbe) <= nmbe_max

    def verdict(self) -> str:
        cv_max, nmbe_max = THRESHOLDS[self.resolution]
        return (
            f"CV(RMSE) {self.cv_rmse:.1%} (limit {cv_max:.0%}), NMBE {self.nmbe:+.1%} (limit ±{nmbe_max:.0%}): "
            + ("meets" if self.passes else "fails")
            + f" ASHRAE Guideline 14 at {self.resolution} resolution"
        )


def fit_metrics(actual: np.ndarray, predicted: np.ndarray, n_params: int, resolution: Resolution) -> FitMetrics:
    """Rows where either value is missing are ignored. Use n_params = 0 for out-of-sample data."""
    a = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)
    both = ~np.isnan(a) & ~np.isnan(p)
    a, p = a[both], p[both]
    n = len(a)
    dof = n - n_params
    if dof <= 0 or n == 0:
        raise ValueError(f"not enough points ({n}) for {n_params} parameters")
    mean = float(a.mean())
    if mean == 0:
        raise ValueError("mean consumption is zero: relative metrics are undefined")
    e = a - p
    sst = float(((a - mean) ** 2).sum())
    return FitMetrics(
        n=n,
        n_params=n_params,
        cv_rmse=float(np.sqrt((e**2).sum() / dof)) / mean,
        nmbe=float(e.sum()) / (dof * mean),
        r2=1 - float((e**2).sum()) / sst if sst > 0 else 0.0,
        resolution=resolution,
    )
