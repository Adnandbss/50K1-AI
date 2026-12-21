# ISOFLOW

Energy managers spend their time on one question: *why did this meter use more than it should?*
This project detects energy drifts on metered sites, and (in progress) an agent investigates each drift with
analysis tools and reports likely causes with their evidence, or says it does not know. A benchmark with known
answers (faults injected into real hourly data) will measure whether the agent beats rules and classic ML.

**Status: phase 2 of 7 (analysis tools).** Ingestion, data-quality checks, baselines and drift detection are done
and tested. The benchmark's 510 cases are generated (train 300, dev 60, test 150, split by building) with their
scoring and a hard cost cap; its success criteria are in `docs/criteria.md`, set before any result. The analysis tools and the two
baselines that see the meter data only (rules, gradient boosting) are in; the agent and the interface come next. Nothing below is claimed beyond what is tested.

## What works today

| Module | What it does | Checked by |
|---|---|---|
| `edrift.data` | Loads the Drammen buildings and the steel plant into one canonical, validated shape (UTC, kWh); weekly aggregation | tests on synthetic files; real data when present |
| `edrift.data.quality` | Reports gaps, stuck meters, zero runs, negative values and spikes, without correcting them | tests on synthetic signals |
| `edrift.baseline.model` | Weekly regression baseline: exhaustive factor search validated on unseen months, outlier refit, robust error | parity with v1 |
| `edrift.baseline.towt` | Time-of-week and temperature model, following LBNL's RMV2.0 (occupied and unoccupied modes); time of week only when there is no weather | tests on synthetic buildings |
| `edrift.baseline.validate` | CV(RMSE), NMBE, R² against named, sourced criteria (ASHRAE Guideline 14, LBNL guidance) | tests |
| `edrift.drift.detect` | z-scores against the baseline, drift episodes, reading errors set aside | parity with v1; synthetic tests |
| `edrift.drift.hourly` | Daily drift episodes against an hourly TOWT reference | used by the benchmark; its sensitivity is a known issue |
| `edrift.analysis` | Twelve tools on one meter: drifts, period comparison, profiles, where the gap sits by hour and day type, base load, schedule, weather sensitivity, meter checks, metadata, document search | tests on a synthetic building with injected faults |
| `edrift.bench` | Fault injection into real data, template context logs, cases and splits, scoring with building-cluster intervals, cost cap | tests on synthetic signals; frozen case files |

**Parity with v1.** The previous version of this project (a single-file HTML dashboard) is the reference: its own
code is run on the 51 weekly Drammen series and the Python port must reproduce it. It does: same factors, same
coefficients and errors to 1e-9, and the same 461 drift episodes.

**Hourly baseline, measured.** TOWT fitted on 2018, 51 hourly series. On the fitted year: median CV(RMSE) 25.9 %,
median R² 0.87; 21/51 series meet LBNL's suggested criteria (R² > 0.7, CV(RMSE) < 25 %, NMBE < 0.5 %) and 16/51
meet ASHRAE Guideline 14's regression-baseline criteria at CV(RMSE) ≤ 25 %. On 2019, which the model has not
seen: CV(RMSE) quartiles 22.4 % / 28.8 % / 34.9 %, median |NMBE| 5.3 %. Hourly whole-building data are hard to
fit; these numbers say how far an hourly reference can be trusted, not that it is good enough. Reproduce with
`uv run python tools/measure_towt.py`.

## Run it

```bash
uv sync
uv run pytest
```

Raw data are not in the repository. Download them, then point `EDRIFT_DATA_DIR` at a folder holding
`drammen/building_<id>.txt` and `acier/Steel_industry_data.csv`:

- COFACTOR Drammen, 45 public buildings, hourly 2018-2022: [doi:10.5281/zenodo.14752397](https://doi.org/10.5281/zenodo.14752397), CC BY 4.0
- UCI Steel Industry Energy Consumption, 15-minute 2018: [UCI dataset 851](https://archive.ics.uci.edu/dataset/851), CC BY 4.0

The parity reference file is in the repository (`tests/fixtures/v1_golden.json.gz`, weekly data derived from
Drammen under CC BY 4.0, see `tests/fixtures/README.md`), so CI checks parity on every push. It is regenerated from
a local checkout of v1 with `uv run python tools/parity/make_golden.py`.

On macOS, if `uv run` says `No module named 'edrift'`, the editable install's `.pth` file got the hidden flag
(Python 3.12 skips hidden `.pth` files): `chflags nohidden .venv/lib/python3.12/site-packages/*.pth`.
Tests are not affected.

## Layout

```
src/edrift/data/       loaders, canonical site, quality checks, weekly aggregation
src/edrift/baseline/   OLS, factor selection, weekly model, TOWT, Guideline 14 metrics
src/edrift/drift/      drift episodes (weekly, and daily from hourly data)
src/edrift/bench/      faults, context logs, cases, scoring, cost cap
benchmark/cases/       the generated cases and their fingerprints
tools/                 parity golden generation, measurements
docs/decisions.md      what was decided and why
```

## License

Code: [MIT](LICENSE). The datasets keep their own licences (CC BY 4.0, see above); they are not distributed here.
