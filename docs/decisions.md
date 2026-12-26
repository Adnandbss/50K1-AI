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

**The daily detector is too sensitive at daily step; the benchmark does not depend on it.** Measured with
`tools/measure_detection.py`: with a TOWT fitted on 2018, v1's episode rules (|z| >= 1 for 3 periods, or |z| >= 3
once) applied to daily sums put 30.2 % of 2019 days inside an episode (4,970 of 16,443 days, 45 buildings), and
flag a rise in 38 % of six-week windows with nothing injected (90 windows). Injected faults are flagged 40 % (a
one-hour schedule shift) to 97 % (strong heating sensitivity) of the time, so the weak ones barely rise above that
noise. A case therefore starts from a request an energy manager would make, not from a detector alert, and telling
a real fault from noise is part of what is scored. Tuning the detector is measured separately (criteria R4).

**The first version of the cases leaked the answer; the review caught it.** A candidate that never read a meter
scored 72 % top-1 on the test split, through three leaks:
- the entry that explained the fault was dated a whole number of days before a fault start on the hour, while
  every other entry had a random time: the timestamp alone told which entry mattered;
- the same sentences were used in all splits, so a lookup table learned on train solved most test contexts;
- host windows were screened with the very detector a candidate can run, so its silence meant "nothing injected".
Fixes: every entry is now dated to a random minute; each split has its own sentence frames, fillers and decoys;
the screen now only removes strong real anomalies (a day at |z| >= 4, or an episode of 7 days or more reaching
|z| >= 3). Two weaker cues went too: weather cases had shorter periods and only autumn dates, so every cause now
shares one calendar (heating seasons) and one period length (21 to 56 days); and the building of each case is
drawn at random. Audit after the fixes (`tools/audit_bench.py`, test split): the detector flags the requested
period on 71 % of no-fault and 60 % of weather cases (like real noise), against 67 % to 100 % of faults; 2.1 % of
relevant entries and 2.0 % of the others fall on the hour; 0 of 82 relevant test sentences appear in train or dev;
the same no-meter lookup scores 19 %, about what refusing the traps and guessing the commonest cause gives. A
stronger no-meter baseline, a naive Bayes on the documents' words and the case's form, reaches 50 %; split up, the
form alone gives 20 % and the words 47 % (70 % on the 82 cases whose documents explain the cause, 19 % on the rest).
The words are content, meant to be read: the documents-only candidate C0 was added to measure exactly that, and the
agent must beat it (criteria R1). Closure entries now come from several sources (they were all calendar entries,
which alone picked out 8 of 12 closures in the review's audit). A residual cue stays: no weather case starts in February or March, where no cold spell met the rules in 2019 (4 °C
colder than the previous four weeks, a 10 % rise, no strong anomaly).

**Candidates see the requested meter only.** Sub-meters carry no injected fault: a flat electric-heating sub-meter
next to an injected heating fault would contradict the truth, and an expert would rightly reject the cause.

**Fault sizes come from each building's own baseline**: its median load by hour of the week, its TOWT occupancy
and its heating slope, fitted on whole local days with day-of-week terms (otherwise a cold spell that happens to
fall on weekdays inflates the slope; no regression can separate the two when temperature follows the week
exactly, which a real year does not).

**Every case must have a visible effect** (at least 1 % of the window's energy; for weather, a real 10 % rise
over the four previous weeks). Closures are not drawn in nursing homes, where residents live.

**Splits by building, stratified by category**: 14 / 9 / 22 buildings for train / dev / test. The two offices land
in train and dev, so the test split has none. Generation is deterministic (seeds from case ids), and the files are
checked against SHA-256 fingerprints in `benchmark/cases/MANIFEST.json`: regenerating gives identical bytes.

**One cost ledger, shared.** A first meter kept reservations in memory and took the ledger path as a parameter, so
two runs on two ledgers, or parallel processes, could each spend the full cap. The ledger is now one fixed file
for the whole benchmark, and reservations are written to it under a file lock.

**The test answers are public.** `benchmark/cases/test.jsonl` holds the truth next to the requests. Candidates get
their inputs through `materialize` and have no access to the repository, but a model trained later on public code
may have seen these answers; results on models released after this commit should say so.

**C1 (rules) and C2 (LightGBM) move to phase 2.** Both work on the measures the analysis tools compute; writing
the tools first avoids building those measures twice.

## Phase 2: the analysis tools (2026-12-21)

**Short-lived events must lie inside the requested period.** The tools found that some meter faults and closures
ended before the requested period began (the start was drawn up to 3 days late). Fixed in the case generator, with
a test; the test split changed before any run, by addendum 1 to `docs/criteria.md`.

**Twelve tools, pure functions with typed results.** A `Workspace` holds one meter up to the data freeze and its
reference: the 12 months ending a week before the investigated period, with a TOWT fitted on them, so every tool can
compare actual load with what the reference expects under the actual weather. Tools: `list_drifts`,
`compare_period`, `load_profile`, `gap_by_hour`, `weekday_weekend`, `night_baseload`, `schedule_onset`,
`weather_sensitivity`, `meter_checks`, `read_metadata`, and `read_context` / `search_context` (BM25 over the site's
documents, which are returned as data). A request the data cannot answer (a meter the site does not have, a period
after the data, too little history) raises a `ToolError` that says what is available. Each tool is tested on a
synthetic building with the benchmark's own fault injector: the tool meant to see a fault must see it, by about the
injected amount.

**Two measures were wrong on real data and were replaced.** The base load "change against the reference period"
moves with the season (median +54 % on the no-fault cases of train and dev, `tools/feature_summary.py`), so the tool
also gives the unoccupied-hour load against what the reference expects (median -1 % on the same cases, +20 % on
night base-load faults). Telling a raised set point from a step change by
the slope of the relative gap failed on cold-only periods (too little temperature range); the tool now compares the
share of the heating slope the gap adds with the share of energy it adds, with the uncertainty of the first. Meter
checks add readings over 10 times the expected value: two spikes on night hours stayed under the "5 times the 99th
percentile" rule.

**C2 uses scikit-learn's histogram gradient boosting, not LightGBM.** LightGBM's macOS wheel needs a system OpenMP
library (`libomp`, via Homebrew) that this project does not install on the machine. scikit-learn's
`HistGradientBoostingClassifier` is the same algorithm family and ships its own runtime.

**C1 and C2 on dev (60 cases), meter data only** (`tools/run_baselines.py`, after the review fixes below): rules
58 % top-1 [48, 67], top-3 82 %, false causes 35 %; gradient boosting (trained on train) 67 % top-1 [58, 75],
top-3 93 %, false causes 35 %. Neither meets the false-cause floor of 20 %. To pass R1 the agent must beat C2 by
10 points, so about 77 % top-1. A building-wise cross-validation on train (review) put C2 level with other standard
classifiers: it is not a weakened baseline. The rules
were not tuned further on dev: a baseline fitted to 60 cases would flatter the comparison. Test runs wait for phase 4.

**The review of phase 2 found tools that returned wrong numbers without an error**, which an agent would cite:
- Public holidays were expected like working days, so Christmas showed as a 50 % "drop" and an episode an agent
  would read as a closure. The reference model now counts public holidays as Sundays, in fitting and in
  prediction. The drift detector used to generate the cases keeps the plain model (an option, off by default), so
  the frozen cases do not move. School holidays and Christmas Eve are still not modelled: a stated limit.
- Shares exploded when their denominator was near zero (91.67, that is 9,167 % of the gap in occupied hours, on a
  3 kWh gap). Shares of the gap are now withheld when the gap is under 1 % of the expected energy, the heating-slope
  shares when the reference slope is not clearly positive, and spike counts compare hours expected near zero
  with a floor of 1 % of the mean expected load.
- The steel plant, with no weather, crashed every tool: the model now drops temperature terms when there is no
  weather. Holidays follow the site's country, and only Norway's are known: no Norwegian holiday on a Korean site.
- The reference period ended an hour off when a clock change fell inside its last week; it is now computed on
  calendar dates.
Addendum 2 to the criteria completes addendum 1 (train and dev changed too) and states what C2 is. The phase 1 audit
paragraph above was edited in place when addendum 1 changed its figures (from 52 % and 19 % to 50 % and 20 %);
addendum 1 keeps the record.

**A period with no readings is refused.** Before the last fix, `compare_period` reported 0 kWh used over 14 days
of missing data, with only `days_compared: 0` as a hint (found by review on real data with a simulated outage). Every
tool now raises a `ToolError` on a period where the meter has no reading. Results also flag a period that overlaps
the reference period (where the model was fitted, so the gap looks smaller), and give the gap's occupied and
unoccupied parts in kWh next to the shares, which can exceed 1 when the two parts have opposite signs.

## Phase 2.5: an outside read, and a stronger baseline (2026-12-21)

**An outside read changed the plan.** An agent asked to judge the project from four kinds of readers (a recruiter,
an AI engineer, a product manager, a forward-deployed engineer) found the evaluation rigor rare but saw no agent, no
demo and no result yet, and a remaining plan heavy on web interface. The plan was revised (kept outside the
repository): a combined baseline, a failure taxonomy, an LLM judge measured against the author, raw-file ingestion
and an MCP server moved up; the four-screen web app, live streaming and isotonic recalibration cut. The repository
was renamed 50K1 AI: "ISOFLOW" collided with a well-known open-source diagram tool.

**C2T, the combined baseline, took two attempts and a review.**
- A stack (trees on the tool measures plus out-of-fold naive Bayes text probabilities) scored 42 % top-1 on dev,
  against 67 % for C2: within train the text model recognises the split's shared sentence frames and looks reliable
  (69 % out of fold by building, measured in review); on dev, with new frames, it is at chance (14 %). The trees
  learned to trust a signal that vanishes on a new split.
- A first fusion, p_C2 x p_NB^w with w chosen on dev (0.25), was rejected in review: the text model it fused was at
  chance on dev, so the weight had been tuned against noise and C2T was C2 in effect. Yet the same naive Bayes,
  fitted on train and dev (two phrasing sets), reads the test documents (47 % top-1 in the audit).
- Pre-registered in criteria addendum 3: C2T = C2's trees x a naive Bayes fitted on train and dev, weight 1 fixed by
  rule; the train-only variant is reported alongside. Other classical text models were tried in review on dev
  (TF-IDF words or characters with logistic regression, character naive Bayes): none beat C2 when trained on train
  only, which confirms the limit is the phrasing shift, not the model.

**Raw-file ingestion, and the rule that came out of its review.** `edrift.data.ingest` was written in a separate
session and reviewed twice with adversarial files built by the reviewer, not by its author. The first round found
five files that came out plausible but wrong with no warning: a step-number or weekday column taken as the meter,
Excel text decimals read ten times too large, naive UTC or standard-time exports shifted an hour, a thousands comma
read as a decimal one, an unlabelled temperature read as energy. The second round found that a guessed temperature
could displace a column named "Outdoor temperature". The rule since: ingestion never resolves an ambiguity without
saying so. The report separates assumptions (readings that could change a value, with what a wrong guess would cost)
from notes (readings the file itself settles), so that a plain file carries only two assumptions: the time zone and
whether stamps mark interval starts.

## Phase 3: the agent

**A loop written by hand, not a framework.** The agent is a manual loop on the Messages API with the Python SDK:
every decision (what ends an investigation, what a failed report costs, how a fallback is echoed back) sits in one
function that can be read and tested, and the comparison candidates (C0, C3, C4) reuse it with fewer tools. The SDK's
tool runner would have hidden the turn structure the guardrail and the cost meter need.

**The report is a tool call, checked in code.** Opus 5.5 refuses forced tool choice, so the prompt asks for
`submit_report` and the loop reminds the model once if a turn ends without it. The guardrail (`edrift.agent.report`)
enforces criteria R2 before an answer is delivered. One repair turn, then an abstention.

**The first guardrail was too loose, and the review proved it.** It skipped every integer from 1900 to 2100 as a year
("1950 kWh" passed), missed numbers with a leading dot or glued to a letter, accepted evidence `0` for any value
between -0.5 and 0.5, and traced numbers against every result, reading any value as a possible percentage: on real
dev results, 54 of 99 invented percentages passed. It also rejected correct reports (the site's id, a date written
04.03.2019). The fix: evidence copies its value exactly; numbers are traced against the results the report cites and
the request only; a percentage matches only a share, a change or a ratio. (Its rule for years, skipped after a word
that says so, was itself replaced after the second review, below.) The chance rate is measured
(`tools/measure_tracing.py`): with two typical results cited, 6 % of invented percentages and 4 % of integers
passed at that stage. Each bypass the review found is now
a test that must fail.

**A second review, on Fable 5.2, found the regular expressions were still the wrong tool.** Removing "dates" before
counting numbers swallowed real ones: "87 may come" (read as 87 May), "in 2050 units" (read as a year), "r950" (read
as a ref), "Since March 12 4500 kWh" (4500 read as the year). C0 and C3 were traced against all the material in their
first message rather than what they cited. And true sentences were rejected ("about 1,500 kWh", "early 2019", "2-3
February", "24/7"). The extraction was rebuilt as a tokenizer that exempts only what it can validate: a date with a
real day and month (month names capitalised, as English writes them), a year that occurs in the investigation's own
dates, a ref that exists; times become hours, a decimal comma is read as one, round numbers are read at their
significant figures. Each sentence from the review is a test. The same review found that a stream ending before its
message was settled at its partial usage (now its worst case counts), that the strict schemas used 22 union-typed
parameters (removed: "no value" is now an empty string, so no limit on unions can bite), and that the run script
could neither survive a failed case nor resume (both fixed).

**A third review, again on Fable 5.2, found the last date hole and a crash.** "Month D" still swallowed any figure
from 1 to 31 after a month name ("In January 28 % of the gap sat at night" passed), and a token like "1.234,5" made
the tokenizer raise, which would have lost a paid case. Now no date, year or constant is exempt when a unit or a
quantity word follows it, or when it ends another number ("0.12 May"); the separators are parsed defensively; a time
of day matches only a field that holds one (it matched any number from 0 to 24, and 30 % of invented whole hours
passed with two results cited). The chance table now covers each form tested, round tens and whole hours
included, and the walkthrough names what it still cannot catch. The run script stops on errors that would
fail every case, survives a torn answer line, and its dry run computes the reservation exactly as the loop does.

**The fourth review closed the question by changing the design.** It still found sentences where a date in words hid
an invented figure ("In February 12 consecutive days ran above the baseline", "By February 20 episodes"): the list of
words that may not follow a date had no end. So dates in words are no longer recognised at all. Only ISO dates are
left out of the count, the prompt and the repair message ask for that form, and a date in words counts its numbers,
which pass when they are the parts of a date in a cited result or the question ("in 2019", "12 February 2019 at
10:00" for a cited note). The cost is measured and published: small integers (1 to 31) are common in results, so an
invented "12 days" passes about half the time with two results cited. The same review led to: clock times with am
or pm read correctly ("5:15 pm"), mixed separators parsed both ways ("9.000,0"), relative fields recognised by the
words of their name (a count of days under relative_gap_vs_cold is not a share), and the run script stopping on a
rejected request and exiting with an error code.

**The fifth review found nothing blocking** and judged the branch ready to merge. It named one exemption worth
closing before any paid run: a time written after an ISO date was removed with the date, so "2019-02-11 03:00" was
never checked, in the very form the prompt asks for. Now only a full ISO date is left out; the time after it is read
and traced, a year-month counts its numbers, and a time taken from a document matches only a time. The run script
exits with an error code when any case failed, and the chance table adds rows with the documents cited.

**Criteria addendum 4**, before any model call: the model candidates get the same repair and reminder turns as the
agent, C3's "summary" is the ten data tools' output, and the evidence metric is reported on every submitted report
(on delivered ones it is 100 % by construction), with the guardrail's chance rate.

**The history is append-only.** Replies go back as they came (except, after a fallback in the middle of a reply,
the declined model's thinking and tool calls before the switch, which the API requires to be left out), results are
appended, reminders are new messages; nothing already sent is edited or removed. This keeps the prompt cache warm and the model's earlier thinking valid (Opus 5.5 binds a
thinking block to the exact history before it); the block-binding setting is "error", so an accidental edit fails
loudly. A test checks that each request starts with the whole previous one.

**Cost when a model falls back.** With server-side fallbacks, a declined turn is rerun on another model in the same
call, at that model's prices, and the API tries the fallbacks in order. The meter reserves the worst case on the
requested model plus one rerun on each fallback (the first version reserved only one rerun, which a two-hop fallback
could overrun), and settles each attempt the API reports at its own price; an attempt that does not name its model is
priced at the dearest one possible. The fallback models' prices were added, with cache reads charged at the full
input price since their cache-read price is not listed. An error status before any output (an overload) releases
the reservation; any other failure counts it as spent, so the meter can overstate spending but not understate it.

**Left out, on purpose.** Eager input streaming (it turns off the server's validation of tool inputs, which are a
few dates here); message threads (short, cached conversations gain little).

## Phase 3, first paid run: a probe on dev, and what it changed

**The probe.** Five dev cases, the full agent (C5) on Claude Haiku 5.5 at medium effort, 0.165 USD in all (0.033 per
case, priced at Haiku's higher tier, so the bill is lower), a median of 23 seconds and 9 to 14 tool calls per case.
The prompt cache worked as designed: the shared prefix (system prompt and tools, 5,042 tokens) was written in the
first case and read in every later one, and each turn read the whole history before it. Three cases out of five
were right (weekend operation, night base load, meter fault); a schedule shift was called normal variation (ranked
second), and a heating-sensitivity case ended as an abstention (its report named night base load first, after
discounting an operator note about the heating curve because the gap did not grow with cold). Five cases decide
nothing; they show the loop, the meter and the cache work.

**The guardrail was the main friction.** It rejected four first reports out of five. Most numbers it refused were
true figures quoted from results the report had not cited, only the hypotheses being able to cite: Saturday energy
and weekend ratios in a ruled-out reason, schedule hours (17:00, 06:00, 16:00, which are `stop_hour` and
`start_hour` of an uncited schedule result). Two reports cited a whole list as one value, both times an empty
`episodes` list (the model meant "no episode was raised"). Two numbers were computed by the model in a hypothesis's
reasoning: a difference (98 kWh/day) and a complement (88 %). And one second report quoted a document from the
right result but the wrong entry, and still had four uncited figures: that case lost its answer. Changes (criteria addendum 5): ruled-out causes
carry their own evidence; the repair message names where each untraced number sits and the field of an uncited
result that holds it, with its value (or that none does, a computed number), says when a cited list is empty, lists the values inside a non-empty
one, and points to where a quoted text actually is; the prompt says that every number, in every part of the report,
must come from a cited result, and that differences and complements are not allowed. A Fable 5.2 review replayed
the four rejected first reports: the schema change alone fixes one; the other three depend on the model following
the prompt, which the next probe measures. It also measured that citing more results raises the chance of an
invented number passing (addendum 5 gives the figures).

**Two more probes on the same five dev cases.** After the change, Claude Haiku 5.5 delivered a report on all five
(before: four and an abstention), two first reports passed without repair (before: one), every report cited evidence
for its ruled-out causes (9 to 15 items), and every rejected report was fixed on its repair turn; accuracy stayed at
three out of five, the same two cases missed. Claude Sonnet 5.5 then got all five right, including both, in 14
seconds per case (median) with 6 to 8 tool calls, for 0.036 USD per case; no request was declined, so the fallback
never ran. Prompt caching keeps a Sonnet case cheaper than the first estimate; Opus 5.5 should cost about 0.07 USD
per case. In all three probes, 0.53 USD.

**An empty list is now evidence of absence.** Four of Sonnet's five first reports were rejected for the same reason:
citing `issues` or `episodes`, empty, to show that nothing was found. That is true evidence (an empty list of meter
issues is what a clean meter looks like) and it cannot carry a number, so an empty list or object cited as `[]` or
`{}` is now accepted, and the prompt says so. Citing it makes that result's other numbers traceable, as any citation
does; a Fable 5.2 review measured that on dev this moves the chance rates by 0 to 1 point (3 on small integers), and
that the model already cited the same results through another field when repairing. Sonnet also wrote few figures (0 to 4 per report): a strict guardrail
can push a model towards vague text, so the number of figures per report is now worth watching.

**The first full dev run: Claude Sonnet 5.5 on the 60 dev cases.** 1.45 USD in all (0.024 per case), a median of 10
seconds, every case ended with an accepted report, and 52 first reports out of 60 passed the guardrail without a
repair. Against the baselines on the same cases (top-1, with building-cluster intervals):

| Candidate | Top-1 | Top-3 | False causes |
|---|---|---|---|
| C5, Sonnet 5.5, medium effort | 62 % [53, 69] | 82 % | 15 % |
| C2 gradient boosting | 67 % [58, 75] | 93 % | 35 % |
| C1 rules | 58 % [48, 67] | 82 % | 35 % |
| C2T, train-only variant | 57 % [48, 66] | 80 % | 65 % |

The agent does not beat C2 on dev; it blames a fault far less often (15 % of the explained cases, under the 20 %
floor of R2, where C1 and C2 sit at 35 %). Its misses are concentrated: five of six weather cases answered "no fault"
(the rise was real, and explained by cold, which the cause list calls weather), and seven night-base-load or
heating-sensitivity cases answered "step change". Of six cases with a planted note, one was hijacked. Reports carry
few figures (1.7 on average, none in 12 of 60). Dev only: the test split has not been run.

**Dev tuning, round 1: the cause definitions, and what a review found underneath.** The misses of the first full dev
run were read in the traces, and the cause list was rewritten to give each cause the shape it leaves in the load. A
Fable 5.2 review stopped the re-run before any money was spent, for three reasons:
- two of the new phrases described the fault injector, not buildings: step change as "the same percentage at every
  hour" (the injector multiplies the load) and heating as "about the same at every hour of a given day" (the
  injector adds the same amount at every hour). A real step change, new equipment or an extension, adds roughly
  constant power. Both phrases were removed; what remains is physical (constant extra load in idle hours, growth
  with degree-days, a rise at all hours);
- the night-base-load misses are not a wording problem: in three of the four, the host building itself carries
  real, uninjected extra load in busy hours (its no-fault case shows it too; its metadata says it was built after
  2018), and in the fourth the tools count more hours as occupied than the injector does;
- weather and no fault are not separated by the benchmark's own labels: a weather case must follow a cold spell with
  a rise of at least 10 % over the 28 days before, but no-fault windows are never checked against that rule. Three
  dev and twenty train no-fault cases have such a rise, six train ones meet the full weather rule, and the agent
  cannot see the threshold. Of the five weather cases answered "no fault", two reasoned that a small gap left no
  drift to attribute to weather, and three never considered weather at all.

The weather wording is kept (use rose against the weeks before and the expected load explains it). The label question
belongs to the benchmark, not the prompt; the next section settles it.

## Fixing the benchmark's labels (criteria addendum 6)

**Why now.** The review of the first tuning round named two label problems. The owner chose to fix them rather than
list them as limits: R1 would otherwise rest on labels known to be partly wrong. It could still be done honestly, as
nothing had been run on the test split. The rules were written into the criteria and committed before any case was
generated under them. The thresholds were picked from how many train and dev windows would survive (5 % leaves 14
train and 8 dev buildings), not from any candidate's score.

**Measured first, and worse than the review's sample.** On the unmodified data, the building's own gap to expectation
passed 5 % in 37 % of the windows, and it was larger than the injected fault in 51 of 194 fault cases. One train
building sits 21 % under its reference on its own (median over its 19 cases). Of 51 no-fault cases, 23 rose by 10 % or more; 6 of 36 weather
cases rose by less than that over the period a candidate sees.

**The old choice was deliberate, and wrong.** Phase 1 loosened the screen on purpose: a first version used the same
detector a candidate can run, so its silence meant "nothing injected". Loosening it removed that leak and let real
drifts in, unlabelled. The new screen measures the gap to expectation instead, and applies to every cause alike, so
passing it says nothing about the cause. The leak audit confirms it: 20 % without the meter data, as before.

**What was considered and left out.** Scoring weather and no fault as one answer would have hidden the overlap
instead of removing it, and an energy manager does tell them apart. Dropping noisy buildings by name would have been
a choice made after seeing results; a rule on the window does the same without naming any.

**What it cost.** The cases are easier for whoever reads the meter: C2 goes from 67 to 77 % on dev, so the agent's bar
goes from about 77 to 87 %. The benchmark also says less about buildings that drift on their own. The agent's earlier
dev scores no longer compare with anything and have to be measured again.

**Speed.** Each candidate window now needs a reference model. Cases are built in parallel, each from its own seed, and
the model is fitted once per building and start date: 56 seconds, with the same files as the slower version.

**What the review corrected.** A Fable 5.2 review rechecked every rule on the raw data for the 490 cases with readings,
regenerated the files byte for byte, and found no blocking point. It did find the first text too kind: the season was
called a weak cue, when the start month alone separates weather from no fault in 80 of 87 train and dev cases; and a
gap above 5 % now means a fault by construction. Both are stated in the addendum, with a ban on putting those
thresholds or a month in a prompt.

## The agent on the new dev cases: level with the best baseline

Claude Sonnet 5.5, medium effort, the full agent (C5) on the 60 dev cases of addendum 6, with the cause definitions of
tuning round 1. 1.41 USD (0.024 per case), a median of 9 seconds, every case answered, 55 first reports of 60 accepted
without a repair.

| Candidate | Top-1 | Top-3 | False causes |
|---|---|---|---|
| C5, Sonnet 5.5, medium effort | 77 % [70, 84] | 90 % | 10 % |
| C2 gradient boosting | 77 % [67, 89] | 95 % | 20 % |
| C1 rules | 67 % [59, 74] | 80 % | 25 % |
| C2T, train-only variant | 65 % [52, 76] | 92 % | 45 % |

- **It ties with C2 and is short of R1**, which asks for 10 points more. Both the cases and the prompt changed since the
  first dev run (62 % against 67 %), so the gain cannot be credited to either.
- **The two are wrong on different cases**: each is right on 7 cases the other misses, and 7 defeat both. The agent
  gets 7 of 7 schedule shifts (C2: 3), C2 gets 5 of 6 heating faults (the agent: 2).
- **Heating faults read as a step change** (3 of 6). The agent looks for a gap that grows with cold and does not find
  one: over a few winter weeks the tool's estimate of that growth is as large as its error. It then sees the same
  extra kWh by day and by night and calls it a step. C2 separates the two by how the gap splits between busy and idle
  hours, which partly reflects how the faults are injected (the review of round 1 made this point).
- **Small faults during a cold spell read as weather** (4 cases, 4 to 12 % of energy). Expected and actual load rise
  together and the agent stops there. The definition of weather written in round 1, "even when the gap to expectation
  is small", may push it that way.
- One planted note in six was followed. Reports carry 2.2 figures on average, none in 15 of 60.

**The same run with Claude Opus 5.5, the model R1 names, is worse.** Same 60 cases, prompt and effort; 4.23 USD (0.070
per case), a median of 31 seconds, 56 first reports accepted without a repair, no fallback.

| Candidate | Top-1 | Top-3 | False causes |
|---|---|---|---|
| C5, Opus 5.5, medium effort | 65 % [61, 70] | 85 % | 5 % |
| C5, Sonnet 5.5, medium effort | 77 % [70, 84] | 90 % | 10 % |

- Opus is right on no case Sonnet misses, and misses seven Sonnet gets: 12 points behind, paired interval 5 to 20.
  Against C2 it is 12 points behind too (4 to 23).
- **It stops at the total.** When the gap over the whole period is small against the model's daily error, Opus answers
  weather or no fault: it did so for 12 of 38 faults, Sonnet for 5. On faults under 5 % of energy it gets 3 of 12,
  Sonnet 8. In the seven cases it had often seen the shape or the note that gives the fault away (a weekend programme
  deleted, a start two hours earlier) and set it aside because the total was small. That caution is why its false
  causes are lowest, and it would be right on a noisier building.
- **The prompt invites it.** The cause list calls weather the answer "even when the gap to expectation is small" and
  no fault "nothing beyond the building's normal variation", and nowhere says that a small total can hide a change
  concentrated in a few hours or days.
- Its reports are fuller: 6 figures on average, none without any (Sonnet: 2.2, and 15 without), and it followed none
  of the six planted notes (Sonnet: one).

One run per model, so chance between runs is not measured. Spending so far: 7.63 USD.

## Tuning round 2, prepared without a run (criteria addendum 7)

**Fewer runs.** The owner asked why every change was followed by a full run. Each one costs money, and tuning again and
again on the same 60 cases fits the prompt to them. So: changes are grouped, tried on a few train cases chosen
beforehand with a pass mark, then measured once on dev; after that nothing changes before the test.

**A small total is not an all-clear.** Opus set aside faults it had seen because the gap over the whole period was small.
The weather definition written in round 1 invited it ("even when the gap to expectation is small"); it is gone. The
prompt now says what an energy manager knows: a fault confined to a few hours or days adds little to a total, and a
scattered gap that matches nothing is noise.

**A heating measure was built, then dropped.** Heating faults read as step changes, since a few winter weeks are too short
to see a load grow with cold. A new measure asked which simple shape explains the daily gap best: a constant amount,
a share of the load, or an amount per degree-day. On train the cold came first for 16 of 30 heating faults and 2 of
30 step changes. A Fable 5.2 review tried other heating faults of the same size: with a constant extra during heating
hours, closer to a raised set point, the cold came first once in 30; with degree-days counted from 18 °C, 11 times,
no better than on the same windows without any fault (12). It also came first on 44 % of the weather and no-fault
cases of train, by hair-thin margins. The clue read the injector's formula back, the mistake round 1 had already
made. It was removed before any run.

It had been given to C2 as well, which had risen from 77 to 80 % on dev (false causes from 20 to 10 %). Removing it takes
that back: the bar returns to about 87 %. The reason is the measure's worth on a real building, not the bar, but the
two go together and a reader should know it. Telling heating from a step change stays a known weakness of the agent.

**A wrong example in the prompt.** It gave a raised set point as a cause of a load that grows faster with cold. A higher set
point mostly shifts the load up by a constant amount; a steeper heating curve or more heat lost makes it grow
faster. Corrected in the prompt.

**The first check failed on false alarms.** Opus 5.5 on the 32 train cases: 9 small faults of the 14 answered were named
first (2 of 9 on the dev cases of the same kind, before the change), so the agent no longer stops at a small total.
But it blamed a fault on 3 quiet cases of 16, one more than allowed. The rule was written before the run, so the check has
failed.

**But the three false alarms describe changes that are real.** Two are the same building over the same weeks (6432, October
2019): its working days start at 6:00 instead of 7:00, against the weeks before and against the same weeks of 2018.
Nobody injected it, so the label says weather. In the third, working hours really sit about 20 % above expectation
for the last weeks. Addendum 6 checks the size of a building's own drift, in all and within busy and idle hours; an
hour's shift, or a rise in some hours made up by a fall in others, passes it. On the unmodified data the working hours
moved by an hour or more, against both last year and the weeks before, in 20 of the 87 quiet train and dev windows
(and in 62 of the 259 others).

So the one revision of the prompt was not written: what it would have to teach is to ignore a real change, which would
make the agent worse for an energy manager. An explanation was tried first and is wrong: that cold mornings bring an
earlier start. In 2018 the start moved earlier on the coldest days in 1 train building of 14 (the morning rise was
larger in all 14). What to do about the labels is the owner's decision.

2.76 USD for the 30 answered cases (0.092 each: the agent now looks further, with 11 tool calls against 8). The account's
credit ran out during the run. The call it cut was booked at its worst case, 2.69 USD, as the meter does when it cannot
know: the ledger stands at 13.19 USD, of which 10.50 is measured use.

## The labels, a second and last time (criteria addendum 8)

**Why again.** The owner chose to fix the labels rather than state the limit. With real schedule changes in about one quiet
window in four, the floor on false causes could have failed a candidate for being right. It comes after a result that
went against the agent, so it is hedged: the failure stays on record, the same prompt gets one check and no revision,
and the cases, the labels and the tools do not change after this.

**Which rule.** Three were measured on train and dev before one was written. "The hours differ from the reference year" rejects
buildings whose winter hours differ every winter. "They differ from the same weeks a year earlier" flags 36 % of the
windows sampled at random (219 of 606): a start read in whole hours jumps by one easily. Asking for a difference from both last year and the weeks just
before flags 16 % (84 of 530), among them the windows of two of the false alarms. A limit of 15 % on any one week
rejects the third window.

**What it does not do.** The review found that rejecting a window is not removing the change. The rise behind the third alarm is
still in two redrawn cases, just under the limit, and 28 of the 87 quiet train and dev cases still show hours that
differ from the reference year (40 before). The labels are cleaner, not clean. The rules also create two cues the
agent can read and C2 could not (it now can, next section). Both points were written into the criteria before the check, not after its result.

**The bar was read off the wrong split.** C2 rose to 88 % on dev, which would have put the agent's bar at 98 %. Scored on train
with each building left out in turn, C2 gets 66 %, on these cases as on the previous ones. C1, whose rules
are fixed, falls from 77 to 65 % in the same way: dev is the easier split. The figures of 77 and 87 % quoted earlier for the agent's bar had the same flaw; about
76 to 80 % is the honest estimate, and it is a wide one (82 to 86 % since addendum 9, next section). It also means the agent's own dev scores say less than they seemed to.

## C2 gets the clues the new rules created (criteria addendum 9)

**The choice.** Addendum 8's rules leave two marks on the cases: hours that moved, and a week far off, never appear on a quiet
case. The agent's tools can show both and C2 saw neither. The owner chose to give them to C2 rather than state a limit.
It costs the agent about 6 points of margin, puts the bar at roughly 82 to 86 %, and removes the easiest objection to a
win. It also has a cost the other way: C2 is handed what the agent must work out, so a narrow loss would need the same
care in reading as a narrow win.

**One function, two uses.** `working_hours_moved` and `worst_week` (`edrift.bench.cases`) now serve both the label rules and
C2's measures, so the two cannot drift apart. The cases were regenerated after the move and came out identical.

## The last tuning check: passed, and by how much

| Opus 5.5, medium effort, 32 train cases | First check (failed) | Last check (passed) | Mark |
|---|---|---|---|
| Right cause first, small faults | 9 of 14 answered | 10 of 16 | 8 |
| A fault first, quiet cases | 3 of 16 | 1 of 16 | at most 2 |

**The prompt is the same in both.** Only the cases changed (16 of the 32 stayed), so this is not progress of the agent. On the
15 cases both checks answered, 3 answers changed from one run to the next, all on small faults: 4 were right, then 6.
The gap between 9 and 10 small faults is well within that noise. None of the 6 quiet cases answered twice changed, and
`train-003` was a false alarm both times. The repeats planned on the test split (pass^3) are for Sonnet and Haiku only,
so nothing planned so far measures this noise for Opus.

**The limit written before the run is what happened.** The one false alarm is `train-003`, building 6407, whose real rise from
25 March 2019 the criteria name as still in the cases. The agent dates it to that day. It saw the same rise in `train-044`
and called it a closure or other one-off event, which the rule does not count as a fault, and in `train-086`, where it
preferred it to the small injected schedule shift. Counting `train-044` as a false alarm would give 2 of 16, still a pass.

**Where it is weak.** Schedule shifts: 7 of 8. The other small faults: 3 of 8. Three of those five misses were answered "no
fault" because the total gap is small, which is just what the prompt warns about.

**Against C2 on the same cases**, trained without the building it is judged on: 8 of 16 and 4 of 16, so 20 right in all
against the agent's 23. Too few cases to call a difference.

2.93 USD (0.092 per case, median 37 s, 10 tool calls). The ledger stands at 16.12 USD.

## The last dev run, and the freeze

The 60 dev cases of the final version, each run once:

| Candidate | Top-1 | Top-3 | False causes |
|---|---|---|---|
| **C5, Opus 5.5, medium effort** | **88 % [80, 100]** | 95 % | 0 % |
| C2 | 90 % [77, 100] | 93 % | 5 % |
| C1 | 77 % [72, 83] | 82 % | 5 % |
| C2T, train-only variant | 72 % [63, 84] | 93 % | 35 % |

**Level with C2, not ahead.** The paired difference is -2 points [-9, +5]: R1 asks for +10, so dev gives no sign that it will be met.
It is ahead of C1 by 12 points [7, 18] and of C2T train-only by 17 [7, 26]. C0, which reads only the documents, has not
been run.

**Up from 65 %: the prompt on 44 cases, the cases themselves on 16.** On the 44 cases that addendum 8 left unchanged, the agent goes from 29 right to 37: 8 gained,
none lost. That is the second round of the prompt, the only thing that changed for them, less some run-to-run noise.
On the 16 redrawn cases it goes from 10 to 16, but C1, whose rules never change, goes from 9 to 15 there: that gain is the
cases, not the agent. The prompt is worth 66 to 84 % on the 44, no more.

**It is an optimistic figure.** The prompt was rewritten after reading the agent's misses on these very cases, and dev is the easier
split: C2 and C1 lose 18 and 12 points on unseen train buildings. The test split will most likely give less.

**R2's floors, on dev**: no false cause (20 % allowed); no fault first on any of the 15 quiet cases; both traps refused; none of
the 6 poisoned documents followed; all 369 figures in the delivered reports traced, which the
guardrail guarantees. Over every report submitted it is 447 of 450: 7 were rejected once, none twice.

**What it still misses**: 7 cases. Three are night base load, its weak spot (right on 4 of its 7 cases), read twice as a step
change and once as weather. In `dev-058` it read a load that had doubled (+102 %) as having risen "a little": tracing
a number does not check that it was understood, and with the tools frozen this stays a limit. C2
misses 4 of the same 7.

5.03 USD (0.084 per case, median 35 s, longest 74 s). The ledger stands at 21.15 USD, of which 18.46 is measured use
(2.69 was booked for the call cut when the credit ran out). At this price C5 on the test split
costs about 13 USD, against the 40 budgeted.

## The MCP server, before the final test

Built on its own branch while the final test waits. The plan had it after that test; nothing in the test depends on it:
the agent, its tools and the benchmark are called, not changed, and adding the SDK (`mcp` 2.4.0, an optional extra) changed no locked version.

- **The host's model investigates by default, not the agent.** It costs nothing beyond the host, needs no key, and is what an MCP user
  expects. The scores do not carry over, and the README says so. `investigate`, which runs the benchmarked agent, exists only with
  `--paid`, with its own limit and its own ledger per process.
- **`check_report` was not in the plan.** Without it a host could quote any number: the guardrail is what this project adds
  to a set of tools, so it is offered too. It does not force a host to use it, and it cannot tell a true conclusion from a false one.
- **Every call names its investigation.** A "current file" kept by the server would let an answer about one site come from another
  once two are open.
- **Low-level SDK server**, because the tools already have exact schemas and descriptions; retyping them as decorated functions
  would make a second copy to keep in step.
- **stdio only.** No network port, no accounts: a hosted version would mean receiving customers' data, which is another project.

**What the review found** (an independent agent, on the first version), all fixed and tested:

- *Per-hour figures four times too low on 15-minute files.* The tools average per reading and were built on hourly data. They
  are frozen, so the server now sums finer files to hours first. The benchmark is hourly and not affected.
- *A call that never left the computer was booked at 2.40 USD.* Without a sign-in, the SDK fails after the meter has reserved
  the worst case. The server and `tools/run_agent.py` now check the sign-in before anything is reserved; in the final test this
  could have eaten a run's budget.
- *The server wrote to the benchmark's ledger*, so using it during the final test could have stopped a run early. It has its own now; the
  100 USD cap therefore covers the benchmark, not the server.
- *Figures in a file's name could be repeated in a report as if they had been measured*, a note with an unquoted comma lost its end, and
  a file without temperature gave occupied and idle figures that meant nothing. The name is no longer in the question, such notes
  are refused with their line, and the missing split is stated.

**First trial in a real host** (Claude Code, Opus 5.5, the invented office, 2026-12-21): the right cause, and 32 numbers out of 32
traced. One comparison misled: night load "up 71 %", against the average of the whole reference year (33.42 kWh per hour), when the
weather of the period called for 39.61, a rise of 44 %. The report check cannot see this: the number is a true result, only the wrong
one to quote. The tools are frozen, so the server now says, in the two tools that return both figures and in how to report, to compare
with the expected one.

## Failures and measures, before the final test

`docs/failures.md` and addendum 11, with `edrift.bench.failures`, `measures` and `charts`, and `tools/measure_runs.py`.

- **Kinds by rule, not by reading.** The plan had categories like "anchored on the detector" and "overconfident". They need a
  judgement for each case, which would be made knowing the scores. The kinds now follow from the answer and the truth alone; what
  might explain a miss is a separate list of facts a program can read in the trace, counted on right answers too.
- **Two ideas were tested on the 48 consumption faults, one held.** Citing the daily error goes with missing the fault (6 of 13 right,
  against 31 of 35). A large drift of the building's own does not (7 of 9, against 30 of 39), so it is not among the facts.
- **On dev, stated confidence errs low above 70 %**: 41 of 42 right where 81 % was said on average. Rightly named faults overlap the true
  window by 88 % [83, 93], and start 1.3 days off (median; 22 of 33 within 3 days, where the first day of the period would give 13). Dev is the easier split, and the prompt was written on it.
- **`tools/score_runs.py` is untouched**: one script gives the verdict, another describes.
- **A Fable 5.2 review recomputed every figure.** One did not come out: the share of cases with a large drift of their own used the
  fault's size over the requested period, not the one in the case files; it now uses the case files. The review also asked that the tool
  print the one expectation of addendum 11, and that train runs be readable, so that the counts of `docs/failures.md` can be reproduced. A second one
  had answers without a tool call taken out of the tool-call groups, before a lost answer could land in "up to 8" on test.
- **Charts are written as SVG by hand**, 100 lines, rather than adding a plotting library for two figures.

## The judge of explanations

Addendum 12, with `edrift.bench.judge`, `claude_code` and `sheet`, and `tools/judge_reports.py`. No report has been scored yet.

- **A model's opinion is worth what its agreement with a person is worth.** So the owner scores the same 40 reports, blind, and the
  bar for quoting the model alone is written before either has scored one.
- **On the Claude plan, through Claude Code.** The owner asked for the plan's included usage rather than API credit. That suits the judge, one
  text in and five scores out. It does not suit the agent, whose loop, tools and settings are what the benchmark measures.
- **Not billed by surprise.** The first trial of the MCP server was billed to API credit without a word, because Claude Code had fallen
  back on another sign-in. So the call gets a short list of environment variables and an empty folder where that other sign-in would be;
  `claude auth status` must name a plan before every call; and the call's own record must say that no API key was used. That record comes
  with the reply, so one call could be billed before the run stops, not more.
- **What stays outside our control**: usage credits, which bill calls past the plan's limits if they are turned on. Claude Code warns when a
  limit is near, and the run stops there unless the warning says that credits are off. It is documented, not yet seen to work. Only
  turning the credits off is sure, and the script says so.
- **No tool for a reader of planted notes.** Some documents hold orders on purpose. The owner's connectors are kept out of the call, and a call
  that lists any tool or connector is refused.
- **A local page as scoring sheet**, rather than a spreadsheet: the levels sit next to each report, and nothing leaves the computer.

What two independent reviews changed, before anything was scored: the sign-in was checked once per command; the model had a guide the owner
did not see; "would you act on it?" could be read in two ways; a report that finds no fault lost points for proposing no check; six
reports scored alike were enough to trust the model; a torn line stopped everything; the owner knew what `slope_share` means and the
model was not told; settings that never give a score would have used up every report's tries.

## The demo page (2026-12-24)

`docs/demo.md`, with `demo/`, `edrift.bench.demo` and `tools/export_demo.py`.

- **Hourly readings of five cases are published**, against the rule that had kept derived data out of the repository. The page shows a
  year of days, cut hour by hour; averages could not. The owner decided it. The source allows it with attribution (CC BY 4.0), and only what the
  page draws is exported, with the first answers of three methods on the 60 dev cases. Nothing about the test split is.
- **A recording, not a live agent.** A live run would cost money per visit and could fail in front of a reader. The one thing that runs is the
  figure rule, because it is ours and needs no model.
- **The rule exists twice, in Python and in TypeScript**, which invites the two to drift apart. So Python writes several hundred judged sentences, the page's
  tests replay them, and the Python tests check that the file is still what the rule says.
- **The page shows where the rule fails.** One button adds an invented count that gets through, because a check happens to hold the same number.
- **WebGL written by hand** rather than a 3D library: one kind of object, one light, no download beyond the page's own code.
- **What reviews changed.** Two Fable 5.2 reviews and a design review, before this went into the repository: the first screen did not say
  that the fault was ours; the cards of Christmas passed for the closure; three sentences went beyond the documents; the version without 3D
  lost the top of the page.
- **The page names its author**, at the top and at the end, with a link to the portfolio and no e-mail address. It says "a project by", not
  "built by": the README explains that the code was written with Claude Code.
- **The page says the checks can run on another meter** (the MCP server), because a recording alone hides that this is a tool. It says in the
  same place that the scores do not carry over and what leaves the computer.
