"""TOWT on the 51 Drammen hourly series: fit on 2018, then score on 2018 (fit) and on 2019 (unseen).

Quality checks run on each year separately, so the unseen year never shapes the fitting data; flagged readings
(stuck, negative, spikes) are left out of fitting and scoring.
Usage: uv run python tools/measure_towt.py   (needs the raw data, see EDRIFT_DATA_DIR)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from edrift.baseline.towt import fit_towt
from edrift.baseline.validate import G14_REGRESSION, LBNL_OPTION_C, fit_metrics
from edrift.data.datasets import drammen
from edrift.data.quality import assess

YEARS = {"fit": ("2018-01-01", "2019-01-01"), "unseen": ("2019-01-01", "2020-01-01")}
G14_20, G14_25 = G14_REGRESSION["under 12 months"], G14_REGRESSION["12 to 60 months"]


def year(load: pd.Series, interval: pd.Timedelta, span: tuple[str, str]) -> pd.Series:
    part = load[(load.index >= pd.Timestamp(span[0], tz="UTC")) & (load.index < pd.Timestamp(span[1], tz="UTC"))]
    flagged = assess(part, interval).mask(part.index).to_numpy()
    return part.where(~flagged, np.nan)


def main() -> None:
    rows = []
    for building in drammen.building_ids():
        site = drammen.load(building)
        temp = site.weather["temp_c"]
        for kind, column in site.meta.primary_meters.items():
            fit_load = year(site.energy[column], site.interval, YEARS["fit"])
            test_load = year(site.energy[column], site.interval, YEARS["unseen"])
            model = fit_towt(fit_load, site.meta.local_tz, temp.loc[fit_load.index])
            index_fit, index_test = pd.DatetimeIndex(fit_load.index), pd.DatetimeIndex(test_load.index)
            fitted = model.predict(index_fit, temp.loc[index_fit].to_numpy())
            unseen = model.predict(index_test, temp.loc[index_test].to_numpy())
            m_fit = fit_metrics(fit_load.to_numpy(), fitted, model.n_params)
            m_new = fit_metrics(test_load.to_numpy(), unseen, 0)
            rows.append({
                "series": f"{building}/{column}", "clipped": int((fitted == 0).sum()), "nmbe_fit": m_fit.nmbe,
                "meter": kind, "cv_fit": m_fit.cv_rmse, "r2_fit": m_fit.r2, "cv_unseen": m_new.cv_rmse,
                "nmbe_unseen": m_new.nmbe, "g14_20": m_fit.meets(G14_20), "g14_25": m_fit.meets(G14_25),
                "lbnl": m_fit.meets(LBNL_OPTION_C),
            })  # fmt: skip
    t = pd.DataFrame(rows)
    n = len(t)
    print(f"{n} series, hourly, TOWT fitted on 2018")
    print(f"fit year (2018):    median CV(RMSE) {t.cv_fit.median():.1%}, median R² {t.r2_fit.median():.2f}")
    print(f"  meets G14 regression baseline, CV <= 20 %: {t.g14_20.sum()}/{n}; CV <= 25 %: {t.g14_25.sum()}/{n}")
    print(f"  meets LBNL Option C guidance (R² > 0.7, CV < 25 %, NMBE < 0.5 %): {t.lbnl.sum()}/{n}")
    bias_only = t[(t.cv_fit <= G14_25.cv_rmse_max) & ~t.g14_25]
    print(
        f"  fail G14 at 25 % on bias alone: {len(bias_only)}, of which clipped at zero: {(bias_only.clipped > 0).sum()}"
    )
    for row in bias_only.itertuples():
        print(f"    {row.series}: NMBE {row.nmbe_fit:+.3%}, {row.clipped} predictions clipped at 0")
    q = t.cv_unseen.quantile([0.25, 0.5, 0.75])
    print(f"unseen year (2019): CV(RMSE) quartiles {q[0.25]:.1%} / {q[0.5]:.1%} / {q[0.75]:.1%}")
    print(f"  median |NMBE| {t.nmbe_unseen.abs().median():.1%}")
    print(t.groupby("meter")[["cv_fit", "cv_unseen"]].median().map(lambda v: f"{v:.1%}"))


if __name__ == "__main__":
    main()
