"""Regression baseline of one consumption series on candidate factors (port of v1's `itgCaler` and `itgModele`).

Steps: drop missing or zero readings; choose factors by `select.search`; fit by OLS; refit once without readings
the fitted model misses by more than 5 robust standard deviations; then measure the model's error at its own step
and at coarser steps (week, month, year) as a robust relative standard error, so that drifts do not widen it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from edrift.baseline.ols import OlsFit, fit_ols
from edrift.baseline.select import Folds, residual_autocorrelation, search, t_shrink

MIN_POINTS = 8
POINTS_PER_FACTOR = 8
MAX_FACTORS = 6
MAX_CANDIDATES = 12
MIN_AVAILABILITY = 0.8
OUTLIER_SIGMAS = 5.0
ROBUST = 1.4826
DRIFT_BETWEEN_YEARS = 0.08

Step = Literal["day", "week", "month", "year"]
STEPS: tuple[Step, ...] = ("day", "week", "month", "year")
CandidateReason = Literal["missing", "too_many", "few_points", "max_factors", "redundant", "t", "gain"]


@dataclass(frozen=True)
class Coefficient:
    factor: str
    value: float
    t: float
    t_corrected: float
    r: float


@dataclass(frozen=True)
class Rejected:
    factor: str
    r: float | None
    reason: CandidateReason


@dataclass(frozen=True)
class BaselineModel:
    series: str
    intercept: float
    coefficients: list[Coefficient]
    rejected: list[Rejected]
    fit: OlsFit
    step: Step
    error: dict[Step, float | None]
    """robust relative standard error of the model, by aggregation step"""
    outliers: int
    cv_error: float | None
    cv_error_null: float | None
    tested: int
    folds: Folds | None
    rho: float
    durbin_watson: float | None
    start: pd.Timestamp | None
    end: pd.Timestamp | None
    yearly_gap: list[tuple[int, float]] | None
    """(year, mean relative gap) when the baseline slides between years by 8 points or more"""

    @property
    def factors(self) -> list[str]:
        return [c.factor for c in self.coefficients]

    @property
    def r2(self) -> float:
        return self.fit.r2 if self.coefficients else 0.0

    @property
    def cv_rmse(self) -> float | None:
        return self.fit.rmse / abs(self.fit.mean) if self.fit.mean else None

    def predict(self, factors: dict[str, np.ndarray], n: int) -> np.ndarray:
        """Reference for n rows; NaN where a chosen factor is missing. Works without factors (flat reference)."""
        if not self.coefficients:
            return np.full(n, self.intercept)
        x = np.column_stack([factors[c.factor] for c in self.coefficients])
        return self.intercept + x @ np.array([c.value for c in self.coefficients])


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    da, db = a - a.mean(), b - b.mean()
    saa, sbb = float((da * da).sum()), float((db * db).sum())
    return float((da * db).sum()) / np.sqrt(saa * sbb) if saa > 0 and sbb > 0 else 0.0


@dataclass
class _Candidate:
    name: str
    data: np.ndarray
    reason: CandidateReason = "gain"
    r: float | None = None
    x: np.ndarray | None = None


@dataclass(frozen=True)
class _Calibration:
    fit: OlsFit
    chosen: list[_Candidate]
    candidates: list[_Candidate]
    reference: np.ndarray
    cv_error: float | None
    cv_error_null: float | None
    tested: int
    folds: Folds | None
    rho: float
    durbin_watson: float | None
    start: pd.Timestamp | None
    end: pd.Timestamp | None


def _calibrate(y: np.ndarray, dates: pd.DatetimeIndex, factors: dict[str, np.ndarray], ok: np.ndarray) -> _Calibration:
    rows = np.flatnonzero(ok)
    candidates = [_Candidate(name, np.asarray(v, dtype=float)) for name, v in factors.items()]
    for c in candidates:
        if np.count_nonzero(~np.isnan(c.data[rows])) < MIN_AVAILABILITY * len(rows):
            c.reason = "missing"
    usable = [c for c in candidates if c.reason != "missing"]
    common = rows[np.all([~np.isnan(c.data[rows]) for c in usable], axis=0)] if usable else rows
    yc = y[common]
    n = len(yc)
    for c in usable:
        c.x = c.data[common]
        c.r = pearson(c.x, yc)
    kmax = 0 if n < MIN_POINTS else min(MAX_FACTORS, n // POINTS_PER_FACTOR)
    trials = [c for c in candidates if c.reason == "gain"]
    if len(trials) > MAX_CANDIDATES:
        for c in sorted(trials, key=lambda c: -abs(c.r or 0.0))[MAX_CANDIDATES:]:
            c.reason = "too_many"
        trials = [c for c in trials if c.reason == "gain"]
    result = search(yc, [c.x for c in trials if c.x is not None], dates[common], kmax) if kmax else None
    chosen = [trials[k] for k in result.choice] if result else []
    for k, c in enumerate(trials):
        if c not in chosen:
            if not kmax:
                c.reason = "few_points"
            elif len(chosen) >= kmax:
                c.reason = "max_factors"
            else:
                c.reason = (result.reasons[k] if result else None) or "gain"

    final = rows[np.all([~np.isnan(c.data[rows]) for c in chosen], axis=0)] if chosen else rows
    fit = fit_ols(y[final], np.column_stack([c.data[final] for c in chosen]) if chosen else np.empty((len(final), 0)))
    # cannot happen after the search's collinearity checks; v1 would keep the chosen factors with undefined
    # coefficients, the port falls back to the mean and drops them
    if fit is None:
        chosen = []
        fit = fit_ols(yc, np.empty((n, 0)))
        assert fit is not None
    x_all = np.column_stack([c.data for c in chosen]) if chosen else np.empty((len(y), 0))
    reference = fit.predict(x_all)
    residuals = y[final] - reference[final]
    rho = residual_autocorrelation(residuals)
    se = float((residuals**2).sum())
    dw = float((np.diff(residuals) ** 2).sum()) / se if se > 0 else None
    return _Calibration(
        fit=fit,
        chosen=chosen,
        candidates=candidates,
        reference=reference,
        cv_error=result.error if result else None,
        cv_error_null=result.error_null if result else None,
        tested=result.tested if result else 0,
        folds=result.folds if result else None,
        rho=rho,
        durbin_watson=dw,
        start=dates[final[0]] if len(final) else None,
        end=dates[final[-1]] if len(final) else None,
    )


def _period_keys(dates: pd.DatetimeIndex) -> dict[Step, np.ndarray]:
    iso = dates.isocalendar()
    return {
        "day": dates.asi8,
        "week": (iso["year"].to_numpy() * 100 + iso["week"].to_numpy()).astype(np.int64),
        "month": (dates.year * 12 + dates.month - 1).to_numpy(),
        "year": dates.year.to_numpy(),
    }


def fit_baseline(series: str, y: np.ndarray, dates: pd.DatetimeIndex, factors: dict[str, np.ndarray]) -> BaselineModel:
    """y: consumption per row (NaN or 0 = no reading). dates: row dates. factors: name -> values (NaN = missing)."""
    y = np.asarray(y, dtype=float)
    base = ~np.isnan(y) & (y != 0)
    if not base.any():
        raise ValueError(f"{series}: no usable reading (all missing or zero), no baseline can be fitted")
    ok = base
    cal = _calibrate(y, dates, factors, base)
    residual = np.where(base & ~np.isnan(cal.reference), np.abs(y - cal.reference), np.nan)
    known = np.sort(residual[~np.isnan(residual)])
    if known.size:
        sigma = ROBUST * known[known.size // 2]
        if sigma > 1e-9 * abs(cal.fit.mean) and np.nanmax(residual) > OUTLIER_SIGMAS * sigma:
            ok = base & ~(np.nan_to_num(residual, nan=-np.inf) > OUTLIER_SIGMAS * sigma)
            cal = _calibrate(y, dates, factors, ok)

    used = ok & ~np.isnan(cal.reference)
    points = dates[base]
    # in days whatever the index resolution (pandas 3 keeps ms, us or ns as given)
    gaps = (
        np.sort(np.asarray((points[1:] - points[:-1]) / pd.Timedelta(days=1))) if len(points) > 1 else np.array([1.0])
    )
    median_gap = gaps[len(gaps) // 2]
    native = 0 if median_gap <= 1.5 else 1 if median_gap <= 10 else 2
    keys = _period_keys(dates)
    error: dict[Step, float | None] = dict.fromkeys(STEPS)
    native_error: float | None = None
    native_n = 0
    for rank in range(native, 4):
        groups = (
            pd.DataFrame({"k": keys[STEPS[rank]][used], "ref": cal.reference[used], "y": y[used]})
            .groupby("k", sort=False)
            .sum()
        )
        positive = groups[groups["ref"] > 0]
        actual, expected = positive["y"].to_numpy(), positive["ref"].to_numpy()
        rel = np.sort(np.abs(actual - expected) / expected)
        n = len(rel)
        dof = n - (cal.fit.p if rank == native else 1)
        e = ROBUST * float(rel[n >> 1]) * np.sqrt(n / dof) if dof > 0 else None
        if rank == native:
            native_error, native_n = e, n
            error[STEPS[rank]] = e
        else:
            error[STEPS[rank]] = (
                e if n >= 6 else native_error / np.sqrt(native_n / n) if native_error is not None and n else None
            )

    yearly = pd.DataFrame({"year": dates.year[used], "gap": (y - cal.reference)[used], "ref": cal.reference[used]})
    per_year = yearly.groupby("year").agg(gap=("gap", "sum"), ref=("ref", "sum"), n=("gap", "size"))
    per_year = per_year[(per_year["n"] >= 90) & (per_year["ref"] > 0)]
    shares = [
        (int(year), float(gap / ref))
        for year, gap, ref in zip(per_year.index, per_year["gap"], per_year["ref"], strict=True)
    ]
    slides = len(shares) >= 2 and max(s for _, s in shares) - min(s for _, s in shares) >= DRIFT_BETWEEN_YEARS

    assert cal.fit.coefs.size == len(cal.chosen), "fitted coefficients do not match the chosen factors"
    shrink = t_shrink(cal.rho)
    return BaselineModel(
        series=series,
        intercept=cal.fit.intercept,
        coefficients=[
            Coefficient(
                c.name,
                float(cal.fit.coefs[j]),
                float(cal.fit.t_values[j]),
                float(cal.fit.t_values[j]) * shrink,
                c.r or 0.0,
            )
            for j, c in enumerate(cal.chosen)
        ],
        rejected=[Rejected(c.name, c.r, c.reason) for c in cal.candidates if c not in cal.chosen],
        fit=cal.fit,
        step=STEPS[native],
        error=error,
        outliers=int(np.count_nonzero(base & ~ok)),
        cv_error=cal.cv_error,
        cv_error_null=cal.cv_error_null,
        tested=cal.tested,
        folds=cal.folds,
        rho=cal.rho,
        durbin_watson=cal.durbin_watson,
        start=cal.start,
        end=cal.end,
        yearly_gap=shares if slides else None,
    )


def interpolate_gaps(values: np.ndarray) -> np.ndarray:
    """Linear fill of missing factor values, constant at the edges (v1's rule before computing references)."""
    v = np.asarray(values, dtype=float)
    g = v.copy()
    n = len(v)
    for i in range(n):
        if np.isnan(g[i]):
            b = i + 1
            while b < n and np.isnan(v[b]):
                b += 1
            before = g[i - 1] if i else np.nan
            after = v[b] if b < n else np.nan
            if np.isnan(before):
                g[i] = after
            elif np.isnan(after):
                g[i] = before
            else:
                g[i] = before + (after - before) / (b - i + 1)
    return g


def reference_curve(model: BaselineModel, y: np.ndarray, factors: dict[str, np.ndarray]) -> np.ndarray:
    """The reference shown next to each reading: factor gaps interpolated, NaN where there is no reading (v1's page)."""
    filled = {name: interpolate_gaps(values) for name, values in factors.items()}
    y = np.asarray(y, dtype=float)
    reference = model.predict(filled, len(y))
    return np.where(np.isnan(y) | (y == 0), np.nan, reference)
