# Decisions

Short entries, newest last. Each says what was decided, why, and what it costs.

## Phase 0: foundations (2026-12-20)

**Python 3.12.** `ruptures` (change-point detection, used later) supports Python 3.13 at most and has had no release
since September 2025. 3.12 leaves room; a hand-written binary segmentation is the fallback if it stalls.

**v1 is the reference, run as is.** Parity is checked against values produced by v1's own dashboard code
(`tools/parity/v1_golden.js`, run by v1's headless bench), not against a re-reading of it. Result: identical factor
choices, coefficients and errors to 1e-9, identical 461 drift episodes over 51 weekly series.

**The golden file and the weekly inputs stay out of git.** They are derived from the raw data, which are never
committed. Cost: CI runs the synthetic tests only; parity runs where the data are. Open question: the data are
CC BY 4.0, so committing the weekly aggregates with attribution would let CI check parity too.

**Two v1 behaviours made explicit.** Porting found two rules that were not in v1's core code:
- Reading errors (gap > 10 × max(reference, median reading)) are removed before drift analysis. v1 patched this
  into the analysis at build time from its forecast module; here it is `drift.detect.reading_errors`, and the
  result keeps which periods were set aside.
- v1 analyses only the window between a site's first and last reading. This changes array lengths, not episodes,
  so the port does not trim; the parity test aligns on the window instead.

**Stuck meter = 24 hours, not 6.** Drammen meters are rounded to 1 kWh, so a quiet night repeats the same value for
6 to 11 hours on most buildings: 4,744 such runs over the 51 series, against 26 runs of 24 hours or more. A whole
day without change, occupied hours included, is the useful signal.

**Steel plant timestamps.** The UCI file stamps the reading that ends at midnight with the day it closes
("01/01/2018 00:00" follows "01/01/2018 23:45"). The loader moves those rows to the next day, and fails loudly if
duplicates remain.

**Time zones.** Drammen files use a fixed +01:00 offset. Weekly parity aggregates in that offset, as v1 did.
Schedule features (TOWT's hour of the week) use Europe/Oslo, because buildings run on the local clock.

**TOWT as the hourly baseline.** The weekly regression cannot see nights, weekends or schedules; the agent's
faults live there. TOWT (time of week + piecewise temperature, occupied and unoccupied modes) is the standard M&V
model at hourly step. Measured on 51 series: median hourly CV(RMSE) 28.8 % on an unseen year, and 23/51 series meet
ASHRAE Guideline 14 on that year. Heat series hold up worse than electricity (38.0 % against 27.7 % median). The
3P/4P change-point model stays out: in v1's lab it degraded 27 of 51 series.

**Type checking.** pyright in standard mode, with `pandas-stubs`: without the stubs, pandas' own annotations
produced 116 false errors; with them, 3 real ones, fixed. Strict mode is not used: numpy and pandas generics make
it mostly noise at this stage.
