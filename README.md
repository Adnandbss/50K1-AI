# energy-drift-agent

Energy managers spend their time on one question: *why did this meter use more than it should?*
This project detects energy drifts on metered sites, and (in progress) an agent investigates each drift with
analysis tools and reports likely causes with their evidence, or says it does not know. A benchmark with known
answers (faults injected into real hourly data) will measure whether the agent beats rules and classic ML.

**Status: phase 0 of 7 (foundations).** Ingestion, data-quality checks, baselines and drift detection are done
and tested. The benchmark, the agent and the interface come next. Nothing below is claimed beyond what is tested.

## What works today

| Module | What it does | Checked by |
|---|---|---|
| `edrift.data` | Loads the Drammen buildings and the steel plant into one canonical, validated shape (UTC, kWh); weekly aggregation | tests on synthetic files; real data when present |
| `edrift.data.quality` | Reports gaps, stuck meters, zero runs, negative values and spikes, without correcting them | tests on synthetic signals |
| `edrift.baseline.model` | Weekly regression baseline: exhaustive factor search validated on unseen months, outlier refit, robust error | parity with v1 |
| `edrift.baseline.towt` | Hourly time-of-week and temperature model (LBNL), occupied and unoccupied modes | tests on a synthetic building |
| `edrift.baseline.validate` | CV(RMSE) and NMBE against ASHRAE Guideline 14 thresholds | tests |
| `edrift.drift.detect` | z-scores against the baseline, drift episodes, reading errors set aside | parity with v1; synthetic tests |

**Parity with v1.** The previous version of this project (a single-file HTML dashboard) is the reference: its own
code is run on the 51 weekly Drammen series and the Python port must reproduce it. It does: same factors, same
coefficients and errors to 1e-9, and the same 461 drift episodes.

**Hourly baseline, measured.** TOWT fitted on 2018 and checked on 2019, 51 hourly series: median CV(RMSE) 26.7 %
on the fitted year, 28.8 % on the unseen year; Guideline 14 (CV(RMSE) ≤ 30 %, |NMBE| ≤ 10 %) is met by 31/51
series on the fitted year and 23/51 on the unseen year. Reproduce with `uv run python tools/measure_towt.py`.

## Run it

```bash
uv sync
uv run pytest
```

Raw data are not in the repository. Download them, then point `EDRIFT_DATA_DIR` at a folder holding
`drammen/building_<id>.txt` and `acier/Steel_industry_data.csv`:

- COFACTOR Drammen, 45 public buildings, hourly 2018-2022: [doi:10.5281/zenodo.14752397](https://doi.org/10.5281/zenodo.14752397), CC BY 4.0
- UCI Steel Industry Energy Consumption, 15-minute 2018: [UCI dataset 851](https://archive.ics.uci.edu/dataset/851), CC BY 4.0

The parity golden file is produced from a local checkout of v1: `uv run python tools/parity/make_golden.py`.

## Layout

```
src/edrift/data/       loaders, canonical site, quality checks, weekly aggregation
src/edrift/baseline/   OLS, factor selection, weekly model, TOWT, Guideline 14 metrics
src/edrift/drift/      drift episodes
tools/                 parity golden generation, measurements
docs/decisions.md      what was decided and why
```
