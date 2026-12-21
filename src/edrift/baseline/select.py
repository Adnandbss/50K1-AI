"""Exhaustive factor selection validated on unseen months (port of v1's `itgChercher` and `itgPlis`).

Every combination of 1 to kmax factors is fitted. A combination is admitted when no two of its factors are
collinear (|r| > 0.9) and every coefficient stands out from zero: |t| >= 2, after shrinking t for the
autocorrelation of the residuals. It is scored by its out-of-fold error: each calendar month is predicted by a
model fitted without it, and the error is the RMSE of those predictions over the mean consumption (a CV(RMSE)
on months the model has not seen). The simplest combination within 3 % of the best error wins, provided it
beats the mean alone. Fits use per-fold cross-product matrices, so each one costs a few small inversions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from edrift.baseline.ols import gauss_jordan_inverse

T_MIN = 2.0
COLLINEAR = 0.9
TOLERANCE = 0.03

Reason = Literal["redundant", "t", "gain"]


@dataclass(frozen=True)
class Folds:
    kind: Literal["month", "point", "block"]
    n: int
    of: np.ndarray  # fold number of each row


def month_folds(dates: pd.DatetimeIndex) -> Folds:
    """One fold per calendar month; under 6 months, 6 contiguous blocks, or leave-one-out under 12 points."""
    n = len(dates)
    months = (dates.year * 12 + dates.month - 1).to_numpy()
    keys = list(dict.fromkeys(months.tolist()))
    if len(keys) >= 6:
        position = {k: i for i, k in enumerate(keys)}
        return Folds("point" if len(keys) == n else "month", len(keys), np.array([position[m] for m in months]))
    if n >= 12:
        return Folds("block", 6, (np.arange(n) * 6) // n)
    return Folds("point", n, np.arange(n))


def residual_autocorrelation(e: np.ndarray) -> float:
    b = float((e * e).sum())
    return float((e[1:] * e[:-1]).sum()) / b if b > 0 else 0.0


def t_shrink(rho: float) -> float:
    """sqrt((1 - rho) / (1 + rho)) for rho > 0 (capped at 0.95): t scaled to the effective number of points."""
    r = min(0.95, rho)
    return float(np.sqrt((1 - r) / (1 + r))) if r > 0 else 1.0


@dataclass(frozen=True)
class SearchResult:
    choice: list[int]
    """indices into the candidate list, in increasing order"""
    error: float | None
    """out-of-fold CV(RMSE) of the choice (of the mean alone when nothing is chosen)"""
    error_null: float | None
    tested: int
    folds: Folds | None
    reasons: list[Reason | None] = field(default_factory=list)
    """why each candidate is not chosen (None for chosen ones)"""


@dataclass(frozen=True)
class _Scored:
    subset: tuple[int, ...]
    error: float


def search(y: np.ndarray, xs: list[np.ndarray], dates: pd.DatetimeIndex, kmax: int) -> SearchResult:
    n, m = len(y), len(xs)
    my = float(y.mean())
    sy = float(np.sqrt(((y - my) ** 2).sum() / n)) or 1.0
    columns: list[np.ndarray | None] = [np.ones(n)]
    for x in xs:
        mu = float(x.mean())
        sd = float(np.sqrt(((x - mu) ** 2).sum() / n))
        columns.append((x - mu) / sd if sd > 0 else None)
    columns.append((y - my) / sy)
    q, yi = m + 2, m + 1
    c = np.column_stack([col if col is not None else np.zeros(n) for col in columns])

    folds = month_folds(dates)
    gp = np.zeros((folds.n, q, q))
    for f in range(folds.n):
        rows = c[folds.of == f]
        gp[f] = rows.T @ rows
    g = gp.sum(axis=0)
    n_in = np.bincount(folds.of, minlength=folds.n)
    eps = 1e-9 * n

    def relative(sse: float) -> float:
        return float(np.sqrt(max(0.0, sse) / n) * sy / (abs(my) or 1.0))

    sse_null = 0.0
    for f in range(folds.n):
        mu = (g[0, yi] - gp[f, 0, yi]) / (n - n_in[f]) if n > n_in[f] else 0.0
        sse_null += gp[f, yi, yi] - 2 * mu * gp[f, 0, yi] + n_in[f] * mu * mu
    error_null = relative(sse_null)

    def evaluate(subset: tuple[int, ...]) -> _Scored | Reason:
        for a in range(len(subset)):
            for b in range(a + 1, len(subset)):
                if abs(g[subset[a], subset[b]] / n) > COLLINEAR:
                    return "redundant"
        idx = [0, *subset]
        p = len(idx)
        inv = gauss_jordan_inverse(g[np.ix_(idx, idx)], eps)
        if inv is None or n - p <= 0:
            return "redundant"
        coef = inv @ g[idx, yi]
        s2 = max(0.0, g[yi, yi] - float(coef @ g[idx, yi])) / (n - p)
        diag = np.diag(inv)[1:]
        t = np.abs(coef[1:]) / np.sqrt(s2 * diag) if s2 > 0 else np.full(len(subset), np.inf)
        if (t < T_MIN).any():
            return "t"
        residuals = c[:, yi] - c[:, idx] @ coef
        if (t * t_shrink(residual_autocorrelation(residuals)) < T_MIN).any():
            return "t"
        sse = 0.0
        for f in range(folds.n):
            gf = gp[f]
            inv_f = gauss_jordan_inverse((g - gf)[np.ix_(idx, idx)], eps)
            if inv_f is None:
                return "redundant"
            coef_f = inv_f @ (g[idx, yi] - gf[idx, yi])
            sse += gf[yi, yi] - 2 * float(coef_f @ gf[idx, yi]) + float(coef_f @ gf[np.ix_(idx, idx)] @ coef_f)
        return _Scored(subset, relative(sse))

    valid = [j for j in range(1, m + 1) if columns[j] is not None]
    admitted: list[_Scored] = []
    tested = 0

    def combine(start: int, subset: tuple[int, ...]) -> None:
        nonlocal tested
        if subset:
            tested += 1
            scored = evaluate(subset)
            if isinstance(scored, _Scored):
                admitted.append(scored)
        if len(subset) < kmax:
            for j in range(start, len(valid)):
                combine(j + 1, (*subset, valid[j]))

    combine(0, ())
    chosen: _Scored | None = None
    if admitted:
        best = min(a.error for a in admitted)
        near = [a for a in admitted if a.error <= best * (1 + TOLERANCE)]
        chosen = sorted(near, key=lambda a: (len(a.subset), a.error))[0]
        if not chosen.error < error_null:
            chosen = None
    subset = chosen.subset if chosen else ()

    reasons: list[Reason | None] = []
    for j in range(1, m + 1):
        if j in subset:
            reasons.append(None)
        elif columns[j] is None:
            reasons.append("gain")
        else:
            scored = evaluate((*subset, j))
            reasons.append(scored if isinstance(scored, str) else "gain")
    return SearchResult(
        choice=[j - 1 for j in subset],
        error=chosen.error if chosen else error_null,
        error_null=error_null,
        tested=tested,
        folds=folds,
        reasons=reasons,
    )
