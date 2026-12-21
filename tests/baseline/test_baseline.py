import numpy as np
import pandas as pd
import pytest

from edrift.baseline.model import fit_baseline, interpolate_gaps, reference_curve
from edrift.baseline.ols import fit_ols, gauss_jordan_inverse
from edrift.baseline.select import month_folds, t_shrink

RNG = np.random.default_rng(7)
WEEKS = pd.date_range("2018-01-01", periods=156, freq="7D")


def heating_degree_days(n: int) -> np.ndarray:
    season = np.cos(2 * np.pi * np.arange(n) / 52)
    return np.maximum(0, 60 + 60 * season + RNG.normal(0, 8, n))


def test_ols_recovers_exact_coefficients_and_leave_one_out() -> None:
    x = RNG.normal(size=(40, 2))
    y = 3.0 + x @ np.array([2.0, -1.0]) + RNG.normal(0, 0.1, 40)
    fit = fit_ols(y, x)
    assert fit is not None
    assert fit.intercept == pytest.approx(3.0, abs=0.1)
    assert fit.coefs == pytest.approx([2.0, -1.0], abs=0.1)
    design = np.column_stack([np.ones(40), x])
    loo = []
    for i in range(40):
        keep = np.arange(40) != i
        beta = np.linalg.lstsq(design[keep], y[keep], rcond=None)[0]
        loo.append(y[i] - design[i] @ beta)
    assert fit.q2 == pytest.approx(1 - np.sum(np.square(loo)) / np.sum((y - y.mean()) ** 2), rel=1e-9)


def test_ols_rejects_collinear_factors() -> None:
    x = RNG.normal(size=40)
    assert fit_ols(RNG.normal(size=40), np.column_stack([x, 2 * x + 1])) is None
    assert gauss_jordan_inverse(np.array([[1.0, 2.0], [2.0, 4.0]]), 1e-9) is None


def test_folds_and_t_shrink() -> None:
    folds = month_folds(WEEKS)
    assert folds.kind == "month" and folds.n == 36
    assert month_folds(WEEKS[:10]).kind == "point"
    assert t_shrink(0.0) == 1.0 and t_shrink(0.6) == pytest.approx(0.5)


def test_baseline_picks_the_true_factor_and_explains_the_others() -> None:
    hdd = heating_degree_days(len(WEEKS))
    y = 1000 + 30 * hdd + RNG.normal(0, 60, len(WEEKS))
    noise = RNG.normal(size=len(WEEKS))
    model = fit_baseline("heat", y, WEEKS, {"hdd": hdd, "copy": hdd * 1.01 + 0.5, "noise": noise})
    assert model.factors == ["hdd"] or model.factors == ["copy"]
    assert model.coefficients[0].value == pytest.approx(30, rel=0.05)
    reasons = {r.factor: r.reason for r in model.rejected}
    assert reasons[{"hdd": "copy", "copy": "hdd"}[model.factors[0]]] == "redundant"
    assert reasons["noise"] in {"t", "gain"}
    assert model.step == "week" and model.r2 > 0.9
    assert model.cv_error is not None and model.cv_error_null is not None and model.cv_error < model.cv_error_null
    assert 0 < (model.error["week"] or 0) < 0.1


def test_baseline_sets_aside_a_gross_outlier_and_ignores_zero_readings() -> None:
    hdd = heating_degree_days(len(WEEKS))
    y = 1000 + 30 * hdd + RNG.normal(0, 60, len(WEEKS))
    y[40] = y[40] * 25
    y[41] = 0.0
    model = fit_baseline("heat", y, WEEKS, {"hdd": hdd})
    assert model.outliers == 1
    assert model.coefficients[0].value == pytest.approx(30, rel=0.05)
    reference = reference_curve(model, y, {"hdd": hdd})
    assert np.isnan(reference[41]) and not np.isnan(reference[40])


def test_no_factor_beats_the_mean_gives_a_flat_reference() -> None:
    y = 500 + RNG.normal(0, 20, len(WEEKS))
    # a factor made exactly uncorrelated with y: its t is 0, so the choice cannot depend on the random draw
    raw = RNG.normal(size=len(WEEKS))
    yc, rc = y - y.mean(), raw - raw.mean()
    unrelated = rc - (rc @ yc) / (yc @ yc) * yc
    model = fit_baseline("flat", y, WEEKS, {"unrelated": unrelated})
    assert model.factors == [] and model.r2 == 0
    assert model.rejected[0].reason == "t"
    assert model.intercept == pytest.approx(y.mean())


def test_interpolate_gaps_matches_v1_rule() -> None:
    v = np.array([np.nan, 1.0, np.nan, np.nan, 4.0, np.nan])
    assert interpolate_gaps(v).tolist() == [1.0, 1.0, 2.0, 3.0, 4.0, 4.0]


def test_empty_series_is_refused_and_a_model_without_factors_still_gives_a_reference() -> None:
    with pytest.raises(ValueError, match="no usable reading"):
        fit_baseline("new meter", np.zeros(len(WEEKS)), WEEKS, {})
    y = 500 + RNG.normal(0, 20, len(WEEKS))
    model = fit_baseline("plant", y, WEEKS, {})
    reference = reference_curve(model, y, {})
    assert reference.shape == y.shape and reference == pytest.approx(np.full(len(y), y.mean()))
