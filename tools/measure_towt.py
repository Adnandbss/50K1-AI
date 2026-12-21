"""TOWT on the 51 Drammen hourly series: fit on 2018, check on 2018 and on 2019 against ASHRAE Guideline 14.

Readings flagged by the quality checks (stuck, negative, spikes) are left out of fitting and scoring.
Usage: uv run python tools/measure_towt.py   (needs the raw data, see EDRIFT_DATA_DIR)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from edrift.baseline.towt import fit_towt
from edrift.baseline.validate import fit_metrics
from edrift.data.datasets import drammen
from edrift.data.quality import assess

TRAIN = (pd.Timestamp("2018-01-01", tz="UTC"), pd.Timestamp("2019-01-01", tz="UTC"))
TEST = (pd.Timestamp("2019-01-01", tz="UTC"), pd.Timestamp("2020-01-01", tz="UTC"))


def main() -> None:
    rows = []
    for building in drammen.building_ids():
        site = drammen.load(building)
        local = site.local_index()
        temp = site.weather["temp_c"]
        for kind, column in site.meta.primary_meters.items():
            load = site.energy[column].copy()
            load[assess(load, site.interval).mask(site.energy.index).to_numpy()] = np.nan
            train = (load.index >= TRAIN[0]) & (load.index < TRAIN[1])
            test = (load.index >= TEST[0]) & (load.index < TEST[1])
            model = fit_towt(load[train], temp[train], site.meta.local_tz)
            fitted = fit_metrics(
                load[train].to_numpy(), model.predict(local[train], temp[train].to_numpy()), model.n_params, "hourly"
            )
            unseen = fit_metrics(load[test].to_numpy(), model.predict(local[test], temp[test].to_numpy()), 0, "hourly")
            rows.append((building, kind, fitted.cv_rmse, fitted.passes, unseen.cv_rmse, unseen.nmbe, unseen.passes))
    columns = ["building", "meter", "cv_2018", "pass_2018", "cv_2019", "nmbe_2019", "pass_2019"]
    table = pd.DataFrame(rows, columns=columns)
    n = len(table)
    print(f"{n} series")
    print(f"median hourly CV(RMSE): fitted year {table.cv_2018.median():.1%}, unseen year {table.cv_2019.median():.1%}")
    print(f"Guideline 14 met: fitted year {table.pass_2018.sum()}/{n}, unseen year {table.pass_2019.sum()}/{n}")
    print(table.groupby("meter")[["cv_2018", "cv_2019"]].median().map(lambda v: f"{v:.1%}"))


if __name__ == "__main__":
    main()
