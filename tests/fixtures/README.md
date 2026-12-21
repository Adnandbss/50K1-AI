# Test fixtures

## `v1_golden.json.gz`

Reference values for the parity tests (`tests/parity/`): for each of the 51 weekly series of 45 Drammen buildings,
the weekly inputs (energy, mean outdoor temperature, degree-days at 17 °C) and what v1's dashboard code computed from
them (baseline model, reference curve, z-scores, drift episodes). Regenerate with `tools/parity/make_golden.py`; an
unchanged result gives identical bytes.

**Data source and licence.** The weekly inputs are derived from the COFACTOR Drammen dataset (Zenodo,
[doi:10.5281/zenodo.14752397](https://doi.org/10.5281/zenodo.14752397)), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes made: hourly readings aggregated to ISO weeks
(energies in kWh, scaled to 168 hours when at least 90 % of hours are present; mean temperature; heating degree-days),
values rounded to 3 decimals, then used as inputs to v1's models. No hourly reading is included. The MIT licence of
this repository covers the code, not these derived data, which remain under CC BY 4.0.
