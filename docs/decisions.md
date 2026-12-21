# Decisions

Short entries, newest last. Each says what was decided, why, and what it costs.

## Phase 0: foundations (2026-12-20 and 21)

**Python 3.12.** `ruptures` (change-point detection, planned for later) was reported to support Python 3.13 at most,
with no release since September 2025 (not re-checked). It is not a dependency yet: nothing is declared before it is
used.

**v1 is the reference, run as is.** Parity is checked against values produced by v1's own dashboard code
(`tools/parity/v1_golden.js`, run by v1's headless bench), not against a re-reading of it. Result: identical factor
choices, coefficients and errors to 1e-9, identical 461 drift episodes over 51 weekly series.

**The parity file is committed; raw data are not.** At first the golden file stayed out of git with the raw data,
so CI could not check parity. Decided on 2026-12-21: commit it (`tests/fixtures/v1_golden.json.gz`, 361 KB). It holds
weekly aggregates and v1's results only, no hourly reading; the source is CC BY 4.0, so it ships with attribution and
a note of the changes (`tests/fixtures/README.md`), and stays under that licence, not MIT. The generator writes
gzip without a timestamp, so regenerating an unchanged result gives identical bytes. Only the test of the weekly
aggregation itself still needs the raw hourly files, and is skipped in CI.

**Two v1 behaviours made explicit.** Porting found two rules that were not in v1's core code:
- Reading errors (gap > 10 × max(reference, median reading)) are removed before drift analysis. v1 patched this
  into the analysis at build time from its forecast module; here it is `drift.detect.reading_errors`, and the
  result keeps which periods were set aside.
- v1 analyses only the window between a site's first and last reading. This changes array lengths, not episodes,
  so the port does not trim; the parity test aligns on the window instead.

**Stuck meter = 24 hours, not 6.** Drammen meters are rounded to 1 kWh, so a quiet night repeats the same value for
6 to 11 hours: 4,744 such runs on 46 of the 51 series, 447 runs of 12 to 23 hours, 26 of 24 hours or more
(`tools/count_flat_runs.py`). A whole day without change, occupied hours included, is the useful signal.

**Steel plant timestamps.** The UCI file stamps the reading that ends at midnight with the day it closes
("01/01/2018 00:00" follows "01/01/2018 23:45"). The loader moves those rows to the next day, and fails loudly if
duplicates remain.

**Time zones.** Drammen files use a fixed +01:00 offset. Weekly parity aggregates in that offset, as v1 did.
By default, weeks and TOWT's intervals of the week use Europe/Oslo, because buildings run on the local clock; a week
then lasts 167 or 169 hours when clocks change, and its energy is scaled to its real length (a first version scaled
every week to 168 hours and dropped the spring week every year; the review caught it).

**TOWT as the hourly baseline, following RMV2.0.** The weekly regression cannot see nights, weekends or
schedules; the agent's faults live there. TOWT is LBNL's model for interval data. The port follows LBNL's RMV2.0 code
(`R/towt_baseline.R`, read on 2026-12-21): fixed knots at 40/55/65/80/90 °F trimmed when fewer than 20 readings lie
beyond them, occupancy by the 65 % positive-residual rule against a 50/65 °F hinge regression, one regression per
mode, no prediction for an interval of the week never seen, negative predictions set to 0. Two differences, stated
in the module: no time weighting (RMV2.0 averages fits weighted around moving centre dates), and not the original
paper's form (Mathieu et al. 2011: equal intervals over the site's range, a single unoccupied slope, manual
occupancy). Measured with `tools/measure_towt.py` on 51 series fitted on 2018: median CV(RMSE) 25.9 % on 2018 and
28.8 % on 2019 (unseen); heat holds up worse than electricity on the unseen year (37.0 % against 27.1 % median). The
3P/4P change-point model stays out: in v1's lab it degraded 27 of 51 series, at weekly step (v1 `labo/RAPPORT.md`).

**Which acceptance criteria, and where they come from.** A first version applied "Guideline 14: CV(RMSE) ≤ 30 %,
NMBE ≤ ±10 % hourly". The review flagged it, and the Guideline 14-2002 text confirms: those are the criteria for
*calibrated simulation* (Table 5-2, note 2). For a whole-building regression baseline, Guideline 14 asks CV(RMSE)
≤ 20 / 25 / 30 % depending on the reporting period (clause 5.3.2.1) and a net determination bias ≤ 0.005 % (clause
5.2.10). LBNL's 2019 draft guidance suggests R² > 0.7, CV(RMSE) < 25 %, NMBE < 0.5 %. `validate.py` now carries each
set under its own name and source. On the 2018 fit, 21/51 series meet LBNL's set and 16/51 meet Guideline 14 at
25 %; six more miss Guideline 14 on bias alone (0.01 % to 0.15 %), all of them series where predictions were
clipped at zero, as RMV2.0 does (`tools/measure_towt.py` lists them). The 2014 edition of Guideline 14 was not checked.

**Type checking.** pyright in standard mode, with `pandas-stubs`: without the stubs, pandas' own annotations
produced over a hundred false errors (116 then, 120 at review); with them, 3 real ones, fixed. Strict mode is not
used: numpy and pandas generics make it mostly noise at this stage.

## Phase 1: the benchmark (2026-12-21)

**The daily detector is too sensitive at daily step; the benchmark does not depend on it.** Run on the real 2019
data with a TOWT fitted on 2018, v1's episode rules (|z| >= 1 for 3 periods, or |z| >= 3 once) applied to daily sums
put 25 % of days inside an episode, and flag a rise in 38 % of six-week windows with nothing injected
(90 windows, 45 buildings). Injected faults are flagged 40 % (one-hour schedule shift) to 97 % (strong heating
sensitivity) of the time: the weak ones barely rise above that noise. So a case does not start from a detector
alert but from a request an energy manager would make, and telling a real fault from noise is part of what is
scored (21 no-fault cases). Tuning the detector is measured separately (criteria R4).

**Host windows are screened on the real data.** The same detector, run on the unmodified data, marks the days
inside an episode; a fault is injected only where none occurs from two weeks before its start to the data freeze.
Real unlabelled drifts would otherwise make the ground truth wrong.

**Fault sizes come from each building's own baseline**: its median load by hour of the week, its TOWT occupancy
and its heating slope. The slope regression includes day-of-week terms: without them, a cold spell that happens to
fall on weekdays inflates it (a test with weekday-aligned temperatures gave 4.2 for a true 3.0).

**Every case must have a visible effect** (at least 1 % of the window's energy; for weather, a real 10 % rise that
prompts the question). Closures are not drawn in nursing homes, where residents live.

**Splits by building, stratified by category**: 14 / 9 / 22 buildings for train / dev / test. The two offices land
in train and dev, so the test split has none. Generation is deterministic (seeds from case ids), and the files are
checked against SHA-256 fingerprints in `benchmark/cases/MANIFEST.json`: regenerating gives identical bytes.

**C1 (rules) and C2 (LightGBM) move to phase 2.** Both work on the measures the analysis tools compute; writing
the tools first avoids building those measures twice.
