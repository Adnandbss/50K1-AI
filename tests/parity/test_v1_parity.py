"""Parity with v1 on the 51 weekly Drammen series (45 electricity, 6 heat).

The golden file is produced by running v1's own dashboard code (tools/parity/make_golden.py). It holds the weekly
inputs v1 used, so this test checks the port of the baseline and the drift detection on identical inputs.
It is skipped when the file is absent (CI has no raw data).
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from edrift.baseline.model import STEPS, BaselineModel, fit_baseline, reference_curve
from edrift.data.aggregate import weekly
from edrift.data.datasets import drammen
from edrift.data.paths import data_dir
from edrift.drift.detect import SeriesDrift, analyse, mark_open

GOLDEN = Path(__file__).resolve().parents[2] / "data" / "parity" / "v1_golden.json"
pytestmark = pytest.mark.skipif(not GOLDEN.is_file(), reason="run tools/parity/make_golden.py first")

REASONS = {
    "redondant": "redundant",
    "t": "t",
    "gain": "gain",
    "manque": "missing",
    "peu": "few_points",
    "max": "max_factors",
    "trop": "too_many",
}
TOL = 1e-9


def values(v: list[float | None]) -> np.ndarray:
    return np.array([np.nan if x is None else x for x in v], dtype=float)


def close(a: float | None, b: float | None, tol: float = TOL) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= tol * max(1.0, abs(b))


@pytest.fixture(scope="module")
def golden() -> list[dict[str, Any]]:
    return json.loads(GOLDEN.read_text(encoding="utf-8"))["series"]


@pytest.fixture(scope="module")
def ported(golden: list[dict[str, Any]]) -> list[tuple[dict[str, Any], BaselineModel, np.ndarray, SeriesDrift]]:
    out = []
    by_building: dict[str, list[SeriesDrift]] = defaultdict(list)
    for s in golden:
        dates = pd.DatetimeIndex(pd.to_datetime(s["dates"], unit="ms"))
        y = values(s["y"])
        factors = {"Tout": values(s["tout"]), "DJ17": values(s["dj17"])}
        model = fit_baseline(s["serie"], y, dates, factors)
        reference = reference_curve(model, y, factors)
        drift = analyse(s["serie"], dates, values(s["conso"]) / 1000, reference, model.error["week"])
        by_building[s["id"]].append(drift)
        out.append((s, model, reference, drift))
    for drifts in by_building.values():
        mark_open(drifts)
    return out


def test_golden_covers_all_series(golden: list[dict[str, Any]]) -> None:
    assert len(golden) == 51
    assert sum(len(s["episodes"]) for s in golden) > 400


def test_factor_choice_and_rejections(ported: list[Any]) -> None:
    for s, model, _, _ in ported:
        g = s["model"]
        assert model.factors == g["choix"], s["id"]
        assert [(r.factor, r.reason) for r in model.rejected] == [(e["nom"], REASONS[e["motif"]]) for e in g["ecartes"]]
        assert (model.tested, model.outliers, model.step) == (g["testes"], g["aberrants"], "week")


def test_coefficients_and_fit_statistics(ported: list[Any]) -> None:
    for s, model, _, _ in ported:
        g = s["model"]
        assert close(model.intercept, g["c"]), s["id"]
        assert all(
            close(c.value, b) and close(c.t, t) for c, b, t in zip(model.coefficients, g["b"], g["t"], strict=True)
        )
        assert close(model.r2, g["r2"]) and close(model.fit.q2 if model.coefficients else None, g["q2"])
        assert close(model.fit.r2_adj if model.coefficients else None, g["r2a"])
        assert (
            close(model.cv_rmse, g["cvrmse"])
            and close(model.cv_error, g["hors"])
            and close(model.cv_error_null, g["horsNul"])
        )
        assert close(model.rho, g["rho"]) and close(model.durbin_watson, g["dw"])
        assert all(close(model.error[step], g["err"][r]) for r, step in enumerate(STEPS)), s["id"]


def test_reference_curve(ported: list[Any]) -> None:
    for s, _, reference, _ in ported:
        expected = values(s["ref"]) / 1000
        assert np.array_equal(np.isnan(reference), np.isnan(expected))
        both = ~np.isnan(expected)
        assert np.allclose(reference[both], expected[both], rtol=TOL, atol=0)


def site_window(golden: list[dict[str, Any]]) -> dict[str, slice]:
    """v1 analyses only the dates between the site's first and last reading, any meter."""
    windows: dict[str, slice] = {}
    for building in {s["id"] for s in golden}:
        readings = np.any([~np.isnan(values(s["conso"])) for s in golden if s["id"] == building], axis=0)
        rows = np.flatnonzero(readings)
        windows[building] = slice(int(rows[0]), int(rows[-1]) + 1)
    return windows


def test_z_scores_and_episodes(golden: list[dict[str, Any]], ported: list[Any]) -> None:
    windows = site_window(golden)
    for s, _, _, drift in ported:
        expected_z = values(s["z"])
        z = drift.z[windows[s["id"]]]
        assert np.array_equal(np.isnan(z), np.isnan(expected_z)), s["id"]
        assert np.allclose(z[~np.isnan(expected_z)], expected_z[~np.isnan(expected_z)], rtol=TOL, atol=TOL)
        mine = [
            (e.start.value // 10**6, e.end.value // 10**6, e.n_periods, e.direction, e.open) for e in drift.episodes
        ]
        theirs = [
            (e["debut"], e["fin"], e["n"], "over" if e["sens"] == "surconsommation" else "under", e["ouvert"])
            for e in s["episodes"]
        ]
        assert mine == theirs, (s["id"], s["serie"])
        for e, x in zip(drift.episodes, s["episodes"], strict=True):
            assert close(e.gap, x["ecart"] / 1000) and close(e.reference, x["ref"] / 1000) and close(e.z_max, x["zmax"])


@pytest.mark.skipif(not (data_dir() / "drammen").is_dir(), reason="raw datasets not available")
def test_weekly_aggregation_reproduces_v1_inputs(golden: list[dict[str, Any]]) -> None:
    """v1 aggregated in the files' fixed +01:00 offset; the weekly port must give back every week and value."""
    for s in golden:
        site = drammen.load(s["id"])
        week = weekly(site, tz="Etc/GMT-1")
        meter = site.meta.primary_meters["electricity" if s["serie"] == "ElImp" else "heat"]
        expected = pd.DataFrame(
            {"y": values(s["y"]), "t": values(s["tout"]), "hdd": values(s["dj17"])},
            index=pd.DatetimeIndex(pd.to_datetime(s["dates"], unit="ms")),
        )
        mine = pd.DataFrame({"y": week[meter], "t": week["temp_mean"], "hdd": week["hdd_17"]}).round(3)
        assert mine.index.equals(expected.index), s["id"]
        # v1 rounded to 3 decimals, after summing in another order: allow one unit of the last digit
        same = np.isclose(mine, expected, atol=1.5e-3, rtol=0) | (mine.isna() & expected.isna())
        assert same.all().all(), (s["id"], s["serie"])
