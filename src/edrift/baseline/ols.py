"""Ordinary least squares for a baseline: y = c + sum(b_k x_k).

Fitted with statsmodels. Before fitting, the factors' correlation matrix is inverted with the same Gauss-Jordan
pivot rule as v1, so a factor set that v1 rejects as collinear is rejected here too.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import statsmodels.api as sm


def gauss_jordan_inverse(a: np.ndarray, eps: float) -> np.ndarray | None:
    """Inverse with partial pivoting; None when a pivot falls below eps (v1's `itgInverse`)."""
    p = a.shape[0]
    m = np.hstack([a.astype(float), np.eye(p)])
    for i in range(p):
        pivot = i + int(np.argmax(np.abs(m[i:, i])))
        if abs(m[pivot, i]) < eps:
            return None
        if pivot != i:
            m[[i, pivot]] = m[[pivot, i]]
        m[i] /= m[i, i]
        for r in range(p):
            if r != i and m[r, i] != 0:
                m[r] -= m[r, i] * m[i]
    return m[:, p:]


@dataclass(frozen=True)
class OlsFit:
    intercept: float
    coefs: np.ndarray
    t_values: np.ndarray
    n: int
    p: int = 1
    mean: float = 0.0
    rmse: float = 0.0
    r2: float = 0.0
    r2_adj: float = 0.0
    q2: float = 0.0
    """1 - PRESS / SST: R² of leave-one-out predictions."""

    def predict(self, x: np.ndarray) -> np.ndarray:
        """x: (n, k) factor values; NaN rows give NaN."""
        return self.intercept + x @ self.coefs if self.coefs.size else np.full(x.shape[0], self.intercept)


def fit_ols(y: np.ndarray, x: np.ndarray) -> OlsFit | None:
    """y: (n,), x: (n, k). None if the factors are collinear (v1's pivot threshold, 1e-9 on standardized factors)."""
    n, k = x.shape
    mean = float(y.mean())
    if k:
        centred = x - x.mean(axis=0)
        norms = np.sqrt((centred**2).sum(axis=0))
        z = centred / np.where(norms > 0, norms, 1.0)
        if gauss_jordan_inverse(z.T @ z, 1e-9) is None:
            return None
    result = sm.OLS(y, np.column_stack([np.ones(n), x])).fit()
    sst = float(((y - mean) ** 2).sum())
    dof = n - (k + 1)
    ok = sst > 0 and dof > 0
    leverage = result.get_influence().hat_matrix_diag
    press = float(((result.resid / np.maximum(1e-9, 1 - leverage)) ** 2).sum())
    return OlsFit(
        intercept=float(result.params[0]),
        coefs=np.asarray(result.params[1:], dtype=float),
        # v1 sets t to 0 when the fit is exact (s² = 0); statsmodels would give inf or NaN
        t_values=np.asarray(result.tvalues[1:], dtype=float) if dof > 0 and result.ssr > 0 else np.zeros(k),
        n=n,
        p=k + 1,
        mean=mean,
        rmse=float(np.sqrt(result.ssr / dof)) if dof > 0 else 0.0,
        r2=float(1 - result.ssr / sst) if ok else 0.0,
        r2_adj=float(1 - (result.ssr / dof) / (sst / (n - 1))) if ok else 0.0,
        q2=1 - press / sst if ok else 0.0,
    )
