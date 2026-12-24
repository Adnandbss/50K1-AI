# Data of the demo page

Written by `tools/export_demo.py`; do not edit by hand.

| File | Content |
|---|---|
| `<case>.json` | One recorded investigation: question, checks and what they returned, report, truth |
| `readings/<case>.json` | 52 weeks of one building, one local day after the other: electricity in tenths of a kWh (24 slots a day), expected use, mean outdoor temperature |
| `exam.json` | The 60 dev cases: kind of building, true cause, first answer of the agent, of machine learning and of the rules |
| `results.json` | The scores of the three methods, with their intervals |

**Source and licence.** The readings and temperatures come from *COFACTOR Drammen dataset* (2025), by
Synne Krekling Lien, Harald Taxt Walnum and Åse Lekang Sørensen (SINTEF Community): 45 public buildings, hourly 2018-2022,
[doi:10.5281/zenodo.14752397](https://doi.org/10.5281/zenodo.14752397), under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The files in `readings/` stay under that licence, not MIT, and so do
the building descriptions, totals and averages in `<case>.json`.

**Changes.** The benchmark added a fault or a closure to the readings of three of the five cases (`truth` in each investigation
says which); values are rounded to a tenth; times are local; the hour that comes twice in autumn keeps its second reading, and
missing readings are `null`. The expected use is computed by this project. The building notes quoted in the investigations are
invented.
