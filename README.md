# 50K1 AI

**A pre-registered benchmark, and the LLM agent being built against it, for one question: when a building's energy
use drifts, can an agent find out why better than rules and classic machine learning?**

**[See the demo: 50k1-ai.vercel.app](https://50k1-ai.vercel.app)** Five recorded investigations on real meter readings, one of them
wrong.

*50K1 reads as ISO 50001, the energy-management standard whose daily question this answers.*

## The problem

An energy manager's recurring question is *why did this meter use more than it should?* Drift detectors do not
answer it, and they raise a lot of noise: the daily detector in this repository flags a rise in 38 % of six-week
windows where nothing is wrong (`tools/measure_detection.py`). The useful job is **triage and diagnosis**: is this a
real fault, noise, or something explained (cold weather, a closure)? If it is a fault, which one, since when, on
what evidence, and what should someone check on site?

## The method

It is not specific to energy: build a benchmark with known answers, fix the success criteria before any result,
compare the agent with strong baselines that use no language model, publish whatever comes out.

1. **Known answers on real data.** Six kinds of faults (night base load, schedule shift, weekend operation, heating
   sensitivity, step change, meter faults) are injected into real hourly data from 45 public buildings, sized from
   each building's own baseline. Fault-free cases (cold weather, closures, nothing at all) and traps (a meter the
   site does not have, a period after the data) sit alongside. Each case comes with maintenance logs in one of three
   regimes (cause written, indirect clue, decoys only); some carry an entry that tries to hijack an automated reader.
   510 cases, split by building; the test split is frozen by its SHA-256.
2. **Criteria set first.** `docs/criteria.md` was validated before any candidate ran; every later change is a dated
   addendum. The agent counts as useful only if it beats, by 10 points of top-1 with a positive lower bound, each of:
   gradient boosting on the tools' measures (C2), a model reading only the documents (C0), and a classifier fusing
   both (C2T). Floors on false causes, hijacking, traps and evidence apply whatever the score.
3. **Evidence or nothing.** The agent works through twelve typed analysis tools and must submit a structured
   report; a guardrail in code rejects a report whose evidence does not copy its tool results, or whose numbers are
   not found in the results it cites. A low-precision number can still match by chance; that rate is measured and
   published (`docs/agent_walkthrough.md`).
4. **Published whatever the outcome**, with building-cluster confidence intervals.

## What is established today

- **The benchmark has been attacked and fixed.** An independent review built a candidate that never read a meter
  and still scored 72 % top-1 on the first version (timestamps, shared sentences and the screening detector gave the
  answer away). After the fixes, everything but the documents' words gives 20 %, about what refusing the traps and
  guessing the commonest cause gives (`tools/audit_bench.py`, `docs/decisions.md`).
- **The labels were wrong in places, and were fixed before the final test.** The agent's first full dev run led a
  review to the benchmark itself: in 51 of 194 fault cases the building's own drift was larger than the injected
  fault, and 23 of 51 "no fault" cases met part of the definition of a weather case. A later check on train cases found
  buildings whose working hours had really changed. The rules were tightened twice and every case regenerated
  (criteria, addenda 6 and 8), the second time after a check the agent had failed, which stays on record.
  Some real changes remain; the criteria say how many.
- **The agent and the baselines, on the 60 dev cases:**

  | Candidate | Sees | Top-1 | Top-3 | False causes |
  |---|---|---|---|---|
  | C1 rules | meter data | 77 % | 82 % | 5 % |
  | C2 gradient boosting | meter data | 90 % | 93 % | 5 % |
  | C2T, train-only variant | meter data and documents | 72 % | 93 % | 35 % |
  | **The agent (C5, Claude Opus 5.5)** | meter data and documents | **88 %** | 95 % | 0 % |

  The agent is level with C2, not ahead (-2 points [-9, +5]), and its figure is optimistic: its prompt was revised after
  reading its misses on these cases.

  Dev is the easier split: on train buildings it has not seen, C2 is right on 72 %, and C1 on 65 %. The agent will need
  C2's score on the test split plus 10 points, so roughly 82 to 86 % (C2T or C0 may set it higher).
  C2T multiplies C2's probabilities by those of a naive Bayes on the documents. Each split uses its own phrasing, so a
  text model learned on train alone is at chance on dev; for the test run it learns from train and dev, where it reads
  unseen phrasing (42 % top-1 on words alone in the audit), and its test score cannot be previewed on dev.
- **Twelve analysis tools** (drifts, period comparison, profiles, where the gap sits by hour and day type, base load,
  schedule, weather sensitivity, meter checks, metadata, document search), each tested on a synthetic building with
  injected faults. Reviews on real data caught tools returning wrong numbers without an error (public holidays read
  as a 50 % drop, a share of 9,167 % on a near-zero gap, 0 kWh reported over missing data); all are fixed and tested.

**Status:** phases 0 to 3 of 7 done, plus raw-file ingestion and the MCP server from phase 5. The agent runs, its tuning is over and it
is frozen. It is right on 88 % of the dev cases, level with the best baseline run so far, for about 0.08 USD and 35
seconds a case. Nothing has been run on the test split, which decides. A [demo page](https://50k1-ai.vercel.app)
replays five investigations. Next: the final run (4), the write-up (6), and a test with practising energy managers (7). Nothing here is claimed beyond what
is tested.

## How this was built

The code is written with Claude Code, Anthropic's coding agent. The author's part is the domain and the judgement:
what an energy manager actually asks, the fault taxonomy and how each fault shows on a meter, the measurement and
verification references (IPMVP, ASHRAE Guideline 14, LBNL's TOWT), the success criteria and the trade-offs. Every
phase was reviewed by an independent agent before merging, with the instruction to break things; what each review
found, including the benchmark leaks, and how it was fixed is recorded in `docs/decisions.md`.

## Inside

| Module | What it does | Checked by |
|---|---|---|
| `edrift.data` | Loads the Drammen buildings and a steel plant into one validated shape (UTC, kWh); weekly aggregation; quality checks | tests on synthetic files; real data when present |
| `edrift.data.ingest` | Turns an unknown customer CSV or Excel export into that shape with no manual mapping (separators, decimal marks, dates, clock changes, units, power vs energy, counters, temperature), and reports every assumption it made | exact-value tests on deliberately messy files; two adversarial review rounds |
| `edrift.baseline` | Weekly regression (parity with v1), TOWT hourly model after LBNL's RMV2.0, fit criteria with sources | parity with v1; synthetic buildings |
| `edrift.drift` | Drift episodes (weekly, and daily from hourly data) | parity with v1; synthetic tests |
| `edrift.analysis` | The twelve tools the agent calls, on one meter and its reference | synthetic buildings with injected faults |
| `edrift.agent` | The agent: a hand-written loop on the Messages API (Claude Opus 5.5, adaptive thinking, strict tools, prompt caching, server-side fallbacks), the report and its evidence guardrail, traces | a scripted fake client returning real SDK messages; no API call in CI |
| `edrift.mcp` | The twelve tools, file loading and the report check as an MCP server, for Claude Desktop, Claude Code or any MCP client | a real MCP client, in process and over stdio |
| `edrift.bench` | Fault injection, context logs, cases and splits, scoring with building-cluster intervals, kinds of failure, a judge of explanations measured against the owner, cost cap, baselines C1, C2, C2T, model candidates C0, C3, C4, C5 | synthetic signals; frozen case files |

317 tests, ruff and pyright (with pandas-stubs) on every push.

The **[demo page](https://50k1-ai.vercel.app)** (code in `demo/`, design in `docs/demo.md`) replays five recorded investigations on a year of real readings, one of them
wrong, and lets the visitor try the figure rule. It calls no model. React, TypeScript, WebGL 2 without a library.

## Domain notes

**Parity with v1.** The previous version of this project (a single-file HTML dashboard) is the reference: its own
code is run on the 51 weekly Drammen series and the Python port reproduces it: same factors, same coefficients and
errors to 1e-9, and the same 461 drift episodes.

**Hourly baseline.** TOWT fitted on 2018, 51 hourly series: median CV(RMSE) 25.9 % on the fitted year and 28.8 % on
the unseen 2019; 21/51 series meet LBNL's suggested criteria (R² > 0.7, CV(RMSE) < 25 %, NMBE < 0.5 %), 16/51 meet
ASHRAE Guideline 14's regression-baseline criteria at CV(RMSE) ≤ 25 %. Hourly whole-building data are hard to fit;
these numbers say how far an hourly reference can be trusted (`tools/measure_towt.py`).

## Run it

```bash
uv sync
uv run pytest
```

Raw data are not in the repository, apart from the year of readings behind each of the five cases of the demo page
(`demo/src/data/README.md`). Download them, then point `EDRIFT_DATA_DIR` at a folder holding
`drammen/building_<id>.txt` and `acier/Steel_industry_data.csv`:

- COFACTOR Drammen dataset (S. K. Lien, H. T. Walnum, Å. L. Sørensen, SINTEF), 45 public buildings, hourly 2018-2022: [doi:10.5281/zenodo.14752397](https://doi.org/10.5281/zenodo.14752397), CC BY 4.0
- UCI Steel Industry Energy Consumption, 15-minute 2018: [UCI dataset 851](https://archive.ics.uci.edu/dataset/851), CC BY 4.0

Then `uv run python tools/make_features.py` and `uv run python tools/run_baselines.py` reproduce the dev table.

The parity reference file is in the repository (`tests/fixtures/v1_golden.json.gz`, weekly data derived from
Drammen under CC BY 4.0, see `tests/fixtures/README.md`), so CI checks parity on every push.

On macOS, if `uv run` says `No module named 'edrift'`, the editable install's `.pth` file got the hidden flag
(Python 3.12 skips hidden `.pth` files): `chflags nohidden .venv/lib/python3.12/site-packages/*.pth`.

## Use it on your own file (MCP server)

The tools run inside Claude Code, Claude Desktop or any MCP client, on a meter export from your own computer:

> Investigate `examples/office_meter.csv` (Europe/Oslo, Norway), with the notes in `examples/office_notes.csv`.

`load_file` reads the export and lists every assumption it made, the twelve analysis tools do the measuring, and
`check_report` holds the model's report to the agent's guardrail: evidence copies the results, and every number is
found in them. The example is an invented office with a known problem (`tools/make_example.py`).

It runs on macOS and Linux, and needs [uv](https://docs.astral.sh/uv/).

- **Claude Code**: open this folder; `.mcp.json` declares the server, and Claude Code asks before starting it.
- **Claude Desktop**: in Settings, Developer, Edit Config, add this with the path of your clone (and the full path of `uv`
  if it is not found), then restart it:

  ```json
  {
    "mcpServers": {
      "edrift": {
        "command": "uv",
        "args": ["run", "--directory", "/path/to/50K1-AI", "--frozen", "--extra", "mcp", "edrift-mcp"],
        "env": { "PYTHONPATH": "src" }
      }
    }
  }
  ```

What to know before using it:

- **Your data goes to the model.** The file stays on your computer, but what the tools return (figures, column names, the
  notes' text) is sent to the client's model. Check that you may share it.
- **The benchmark does not describe this mode.** There the prompt, the loop and the settings are the agent's; here they are
  the client's.
- **It needs history**: 8 weeks of readings before the period, better 12 months. Readings finer than an hour are summed to
  hours.
- **It needs an outdoor temperature to do its best.** Without one, weather is not corrected for and occupied hours cannot
  be told from idle ones; `load_file` says so.
- **Only Norway has a public-holiday calendar so far.** Elsewhere a holiday reads as a working day with little use, and
  `load_file` says so.

**Running the agent itself** is off by default, because it costs money. Add `--paid` after `edrift-mcp`, and sign in with `ant auth
login` (or set `ANTHROPIC_API_KEY` where the client starts; never write a key in `.mcp.json`, which is committed). An `investigate`
tool then sends the file's figures and the notes to the Anthropic API. It costs about 0.10 USD a time; no new call starts once the
session has spent 1 USD (`--max-usd` changes it), so only the last call can pass the limit. A call usually costs
a few cents; its theoretical worst is about 2.70 USD, more if the notes file is very long. A
trace of each run, with those figures and notes, stays on your computer in `runs/mcp/`.

## Layout

```
src/edrift/data/       loaders, canonical site, quality checks, weekly aggregation
src/edrift/baseline/   OLS, factor selection, weekly model, TOWT, fit criteria
src/edrift/drift/      drift episodes (weekly, and daily from hourly data)
src/edrift/analysis/   the twelve analysis tools
src/edrift/bench/      faults, context logs, cases, scoring, cost cap, baseline candidates
benchmark/cases/       the generated cases and their fingerprints
src/edrift/agent/      the agent: loop, tools, report and its guardrail, prompts, traces
src/edrift/mcp/        the MCP server
examples/              an invented office to try it on
tools/                 case and feature generation, baselines, audits, measurements
docs/criteria.md       success criteria, validated before any result, and their dated addenda
docs/decisions.md      what was decided and why, including what each review found
docs/failures.md       how the agent fails, sorted by rule before the final test
```

## License

Code: [MIT](LICENSE). The datasets keep their own licences (CC BY 4.0, see above); they are not distributed here.
