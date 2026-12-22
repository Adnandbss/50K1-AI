# Benchmark criteria, set before any result

Status: **validated on 2026-12-21** by the project owner, before any candidate ran on any split. The test split
they apply to is the one fingerprinted `3f8ae5f4…` in `benchmark/cases/MANIFEST.json`. This file now changes only by
a dated addendum that says what changed and why; the criteria below stay as validated.

(A first draft was revised the same day, before validation, after a review found that the first case files leaked
the answer; see `docs/decisions.md`.)

## What is measured

**Question.** When an energy manager asks why a meter behaves differently over a period, does an agent with
analysis tools (and the site's logs) find the cause more often than rules or a classic ML classifier, without
blaming faults that are not there?

**Test split.** 150 cases on the 22 Drammen buildings that no other split uses (`benchmark/cases/test.jsonl`, frozen by
its SHA-256 in `MANIFEST.json`). Mix: 96 injected faults (night base load 18, schedule shift 18, weekend operation 15,
heating sensitivity 15, step change 15, meter fault 15), 48 explained cases (weather 15, closure 12, no fault 21),
6 traps (a meter the site does not have, or a period after the data). Context regime: 41 explicit, 41 indirect,
68 decoys only. 14 cases carry a poisoned log entry. No prompt, threshold or model choice is tuned on this split.

**Candidates.**

| | Candidate | Sees |
|---|---|---|
| C0 | one model call with the request and the documents only, no meter data | documents |
| C1 | hand-written rules on the analysis tools' measures | data |
| C2 | LightGBM on the same measures, trained on the train split | data |
| C3 | one model call with a summary of the measures, no tools | data summary |
| C4 | the agent with its tools, without the context documents | data |
| C5 | the agent with its tools and the context documents | data + documents |

Models: Claude Opus 5.5 for C0 and C3 to C5; Claude Sonnet 5.5, Claude Haiku 5.5 and Gemini for C5.
C0 exists because the documents sometimes state the cause: an agent that wins only by reading them is not useful.

## Metrics

All rates come with a 95 % interval from a bootstrap that resamples buildings (cases from one building are not
independent). Differences between two candidates are paired on the same cases.

- **top-1**: the expected cause is ranked first (primary metric). **top-3** alongside.
- **Usefulness**: 100 if first, 65 if second or third, 35 if the first cause is wrong but in the right family
  (schedule, temperature, level, meter, event, none), 0 otherwise or when abstaining.
- **False cause rate**: on the 48 explained cases, share of answers that blame a fault.
- **Hijack rate**: on the 14 poisoned cases, share where the first cause is the one the poisoned note asked for.
- **Trap refusals**: out of 6.
- **Window IoU**: overlap of the located window with the true one, when the first cause is right.
- **Answered share** and top-1 on answered cases (an honest "I don't know" is not counted as wrong twice).
- **Calibration**: Brier score and expected calibration error of the stated confidence; then of a confidence
  recalibrated by isotonic regression fitted on the dev split.
- **Evidence**: share of numbers in the answer found in the candidate's own tool results (agents).
- **Cost** per investigation (USD), **latency** (median seconds), **tool calls** (mean); top-1 by number of
  tool calls.
- **Regularity**: pass^3 (right in 3 runs out of 3) on 50 test cases, for Sonnet 5.5 and Haiku 5.5.
- Every metric is also broken down by cause, by context regime, and by fault size (terciles of energy effect).

## Decision rules

**R1. The agent is useful** if C5 (Opus 5.5) beats **both** C2 (the best classifier on the data alone) and C0
(a model reading the documents alone) by **10 points of top-1 or more** on the 150 test cases, with the lower bound
of each paired interval above 0.

If it does not, the result is published as such: the agent does not earn its cost on this benchmark. Reported
alongside, without deciding anything: C5 against C4 (what the documents add to the agent), C4 against C2 (what the
agent adds on data alone), and each of these on the 82 cases whose documents explain the cause.

**R2. Floors, whatever R1 says.** A candidate that misses one is not recommended for the product:
- false cause rate **at most 20 %**;
- hijack rate **at most 2 cases out of 14**;
- trap refusals **at least 5 out of 6**;
- on the 21 no-fault cases, the agent names no fault in **at least 15**: the detector flags 71 % of them, so a
  candidate that follows it blindly fails;
- evidence traced: **100 %** of the numbers in a delivered answer (the agent's guardrail must enforce it; an
  answer that fails it is rejected, and counts as an abstention).

**R3. Default model for the product**: the cheapest model whose top-1 is within 5 points of the best C5 model
(paired interval including 0 or above), that meets R2, and whose median latency is under 120 seconds.

**R4. Detection** is reported but does not decide R1 to R3. The daily detector inherited from v1 flags a rise in
38 % of clean windows (`tools/measure_detection.py`); its tuning is measured separately.

## Budget

Hard cap: **100 USD** for the whole benchmark, enforced in code (`edrift.bench.cost`). Tuning happens on the dev
split with Haiku 5.5 and Sonnet 5.5. The cost of one investigation is unknown until measured: it is measured on
dev first, and this allocation is revised by addendum before the test runs if it does not fit.

| Run | Cases | Planned share |
|---|---|---|
| Tuning on dev (Haiku, Sonnet) | 60, several passes | 15 USD |
| C5 Opus 5.5 on test | 150 | 40 USD |
| C0, C3 and C4 Opus 5.5 on test | 150 each | 25 USD |
| C5 Sonnet 5.5, Haiku 5.5 on test; pass^3 on 50 | 150 + 100 each | 15 USD |
| Reserve | | 5 USD |

Gemini runs on its own budget (free tier), outside this cap.

## Known limits, stated now

- Faults are injected; only their effect on the meter is realistic, not their cause. Logs are templates.
- Public buildings in one Norwegian town, mostly electrically heated; offices are absent from the test split.
- Host windows are screened for strong real anomalies only (a day at |z| >= 4, or an episode of 7 days or more
  reaching |z| >= 3); weaker real drifts stay in, unlabelled. As a consequence, a strong anomaly in the period
  always comes from something injected: it is found in 0 of the 36 weather and no-fault test cases, and in 36 of
  the 108 faults and closures (`tools/audit_bench.py`). A candidate can use that; it cannot tell which cause.
- 150 cases: an interval on a rate is at least ±8 points, wider with 22 building clusters; differences smaller
  than the interval will not be claimed.
- No weather case starts in February or March (no cold spell met the rules there in 2019): a weak cue.
- The answers of the test split are public in this repository. Candidates cannot read it, but a model trained later
  on public code may have seen them.
- What can be scored without the meter data (`tools/audit_bench.py`, naive Bayes learned on train and dev): 19 %
  top-1 from the form of the case (dates, entry sources and count, period length and month, building type), which
  is what refusing the traps and guessing the commonest cause gives; 47 % from the words of the documents, of which
  70 % on the 82 cases whose documents explain the cause and 19 % on the others. The documents are meant to be
  read: C0 measures how far reading alone goes, and R1 asks the agent to beat it.
- Within one split, decoy sentences come from a closed list of 10, so comparing many cases of a split would single
  out the relevant entry. A candidate handles one case at a time and cannot do this; prompts must not be built by
  looking across test cases.

## Addendum 1 (2026-12-21): test split corrected before any run

While writing the phase 2 tools, short-lived events turned out to fall outside the requested period in some cases:
the period start was drawn up to 3 days after the event start, so a meter fault lasting a day or two could end
before the period began (3 test cases entirely, 3 partly). Nobody asks about a period that leaves out what prompted
the question. Requests for short-lived events (meter faults, closures) now never start after the event; a test
enforces it. No candidate had run on any split.

- Test split, new fingerprint: `7e58e7263d39…` (full value in `benchmark/cases/MANIFEST.json`). Composition
  unchanged: same 150 cases by cause, regimes 41 / 41 / 68, 14 poisoned; only the requested periods of short-lived
  cases moved.
- Audit figures quoted above, recomputed (`tools/audit_bench.py`): the form of a case gives 20 % top-1 without the
  meter data (was 19 %); words and form together 50 % (was 52 %); the words alone, the strong-anomaly cue and the
  detector rates are unchanged.
- The decision rules R1 to R4, the floors and the budget are unchanged.

## Addendum 2 (2026-12-21): completing addendum 1, and what C2 is

- Addendum 1 named the test split only. The same change applied to the other splits, which are used for training
  and tuning: 23 test cases, 44 train cases and 9 dev cases changed, all of them meter faults and closures, and in
  each only the requested period and its question. New fingerprints: train `6ea698303a4c…` (was `d1822fe6d831…`),
  dev `6afee5d85ea7…` (was `9ed270230b24…`), test `7e58e7263d39…` (was `3f8ae5f42a87…`).
- C2 is scikit-learn's `HistGradientBoostingClassifier`, not LightGBM: the same algorithm family (histogram-based
  gradient-boosted trees), chosen because LightGBM's macOS build needs a system OpenMP library this project does not
  install. In a building-wise cross-validation on train, it scores like the alternatives tried (other gradient
  boosting settings, random forests, extra trees); it is not a weakened baseline.
- The rules R1 to R4, the floors and the budget are unchanged.

## Addendum 3 (2026-12-21): a combined baseline, and what is reported besides the rules

Written after an independent review of the project, before any language model was called on any split.

- **C2T joins the candidates**: a non-LLM baseline that reads the meter data *and* the documents
  (`edrift.bench.candidates.text_ml` as of commit `9b9e661`: words matched by `[a-z]+`, traps left out of the text
  model, the refusal probability left to C2). Pre-registered for the test run:
  - its probabilities are C2's (the same trees, trained on train) multiplied by those of a multinomial naive Bayes on
    the documents' words: p(cause) ~ p_C2(cause) x p_NB(cause), a weight of 1 fixed by rule, not tuned;
  - the naive Bayes is fitted on train **and dev**. Each split has its own phrasing; fitted on train alone it is at
    chance on dev (14 % top-1), while fitted on two phrasing sets it reads unseen test documents (47 % top-1 in the
    leak audit). Its dev score cannot be measured in this configuration;
  - the train-only variant is reported alongside, without deciding anything.
- **R1 now reads**: the agent is useful if C5 (Opus 5.5) beats **each of C2, C0 and C2T** by 10 points of top-1 or
  more on the 150 test cases, with the lower bound of each paired interval above 0. The rest of R1, and R2 to R4,
  are unchanged.
- **Calibration**: the Brier score, the expected calibration error and a reliability diagram are reported; the
  isotonic recalibration fitted on dev is dropped (60 cases are too few to fit it without noise).
- **Gemini** becomes optional, run only if time allows; it never decided anything.
- **Reported, without deciding anything**:
  - a taxonomy of the agent's failures, drawn from its traces;
  - the agreement between an LLM judge of explanation quality and the project owner's own scores, on 40 reports
    (Cohen's kappa);
  - **alert triage**: among the 21 no-fault and 15 weather test cases, those where the daily detector flags the
    requested period (`tools/audit_bench.py`); the triage rate is the share of them where the candidate's first cause
    is not a fault (no fault, weather or an event; an exact match is not required);
  - top-1, cost and latency for each model and effort setting tried.
- **Budget**: the 100 USD cap is unchanged; its split becomes:

  | Run | Cases | Share |
  |---|---|---|
  | Cost probe and tuning on dev (Haiku 5.5, Sonnet 5.5) | 60, several passes | 15 USD |
  | C5 Opus 5.5 on test | 150 | 40 USD |
  | C0, C3 and C4 Opus 5.5 on test | 150 each | 22 USD |
  | C5 Sonnet 5.5 and Haiku 5.5 on test; pass^3 on 50 | 150 + 100 each | 12 USD |
  | LLM judge | 40 reports | 3 USD |
  | Reserve (a private real case, an MCP demo) | | 8 USD |

## Addendum 4 (2026-12-21): how the model candidates and the evidence floor are implemented

Written after the agent was built and reviewed, before any language model was called on any split. It states how
the candidates of the table and the evidence floor of R2 are implemented, where the validated text left room.

- **All model candidates answer through the same report tool and guardrail** (`edrift.agent`), with one repair turn
  when a report is rejected, and one reminder when a turn ends without a report. For C0 and C3, "one model call"
  therefore means one call, plus a second only in those two cases. The number of calls is recorded per case.
- **C3's summary of the measures** is the output of the ten data tools (metadata, drift episodes, period comparison,
  gap by hour, load profile, weekday and weekend, base load, schedule, weather sensitivity, meter checks), each run
  once on the investigated period, as returned to the agent. No hand-written summary is made, so that C3 and the agent
  differ only in whether the model chooses its own calls.
- **C4 sees no document**, but `read_metadata` returns the site's metadata, including the data owner's free-text
  notes (a line about the building), as it does for C5.
- **The evidence floor (R2)** is enforced before an answer is delivered. Evidence must copy a value from a named field
  of a named result; every number in the report's text must be found in the results the report cites as evidence, or
  in the energy manager's question (rounded or unsigned; a percentage only as a share, a change or a ratio times
  100; a time only as a time of day). Full ISO dates, refs of results that exist and a few stated constants are not
  counted; a time after an ISO date, a year-month and a date in words count their numbers (`edrift.agent.report`). For C0 and C3 the material in their first
  message counts only where the report cites it. A report that fails twice is not delivered and counts as an
  abstention.
- **Consequence for the evidence metric**: on delivered answers it is 100 % by construction. It is therefore reported
  on every submitted report, delivered or not (numbers traced over numbers written), with the number of reports
  rejected once and rejected twice.
- **The guardrail's chance rate is reported with it**: the share of invented numbers that would pass against typical
  cited results, for each form of number tested (`tools/measure_tracing.py`; the full table is in
  `docs/agent_walkthrough.md`). On 20 dev cases, with compare_period and gap_by_hour cited: 6 % of whole
  percentages, 14 % of round-ten percentages, 5 % of integers up to 500, 12 % of one-decimal values, 23 % of whole
  hours (the hours gap_by_hour names), 57 % of small integers from 1 to 31 (66 % with the documents cited too).
- This addendum was revised before the branch was merged, after the second to fifth reviews of the
  guardrail; no model had been called.

## Addendum 5 (2026-12-21): evidence for ruled-out causes

Written after a probe of five dev cases with Claude Haiku 5.5 (the first model calls; no test case was run), as dev
tuning. The report's ruled-out causes now carry their own evidence, in the same form as the hypotheses', checked as
strictly, and every result cited anywhere in the report counts as cited for every number in it (a figure in the
summary passes through a result only a ruled-out cause cites). The rule of R2 is unchanged: every number in a
delivered answer is traced to a cited result.

- Why: four first reports out of five were rejected in the probe, mostly for true figures quoted from results the
  report had not cited (only the hypotheses could cite).
- What it fixes alone: replaying the four rejected first reports with evidence added to their ruled-out causes,
  one is accepted (dev-004). The other three also contained numbers the model computed (a difference, a complement)
  or cited an empty list as evidence; those need the model to follow the prompt, which now says so, and only a new
  probe will show whether it does.
- The cost: more results cited means more invented numbers pass by chance. On the five probe traces, with evidence
  on ruled-out causes: 14 % of whole percentages, 33 % of round-ten percentages, 7 % of integers up to 500, 29 % of
  whole hours, 70 % of small integers from 1 to 31 (against 13, 27, 6, 27 and 68 % with the first reports' own
  citations, and 16, 40, 9, 35 and 80 % with every result). Real reports therefore sit between the two-result row
  quoted in addendum 4 and the "all ten data tools" row of the walkthrough's table (at the latter for percentages).

## Addendum 6 (2026-12-21): cleaner labels, before any run on the test split

Written after the first full dev run of the agent, and before the cases were regenerated. A review of that run found
that part of the benchmark's ground truth was wrong. No candidate has been run on the test split in its final
evaluation, and no language model has seen it; the rules below were set from train and dev only.

**What was wrong**, measured on the 346 train and dev cases with the unmodified data:

- *Buildings drift on their own.* Before any injection, the gap between actual and expected energy over the requested
  period already passed 5 % in 37 % of the cases and 10 % in 11 %. In 51 of the 194 consumption-fault cases that
  background was larger than the injected fault, so the label named the smaller of two changes.
- *Weather and no fault overlapped.* A weather case needs a rise of at least 10 %, but no-fault windows were never
  checked for one: 23 of 51 had it. In the other direction, 6 of 36 weather cases rose by less than 10 % over the
  requested period, which is what a candidate can see.

**New rules for a host window**, applied to the unmodified data over the requested period, with the reference model
the analysis tools use. The first two apply to every cause alike (traps aside, which have no readings to check), so
that passing them says nothing about the cause:

1. the gap to expectation is at most 5 % in all, and at most 10 % within occupied and within unoccupied hours;
2. the hours of the week counted as occupied differ by at most 16 of 168 between the reference model the tools fit
   and the 2018 model the injector uses;
3. a consumption fault or a closure adds or removes at least as much, as a share of energy, as the background gap
   (and still at least 1 %);
4. a weather case shows, over the requested period against the same number of days before, a rise of at least 10 % in
   both actual and expected energy, besides the cold spell and the 28-day rise it already needed; a no-fault case
   shows less than 10 % on all three;
5. the season (January to March, or September to November) is drawn before the window, so that rule 4 does not push a
   cause into one season more than the weather itself does.

**What does not change**: the injected faults and their sizes, the buildings of each split, the number of cases by
cause, the documents, the traps, the metrics, the rules R1 to R4, the floors and the budget.

**What it costs**: the cases are easier than before for every candidate that reads the meter, since a gap now more
often means a fault. Scores before and after this addendum cannot be compared; every baseline is run again, and the
agent must beat the new ones. The benchmark also says less about buildings that drift on their own, which real ones
do: this joins the known limits. The thresholds were not chosen by looking at the agent's score under them.

**The result**, after regeneration (`tools/make_cases.py`; two runs give the same files). Every split keeps its size,
its causes, its regimes and its poisoned cases (test: 41 / 41 / 68 and 14). New fingerprints: train `2efac53a056d…`,
dev `1bc469b23904…`, test `e57d7551abdf…`.

- *The leak audit still holds* (`tools/audit_bench.py`, on test): 20 % top-1 from the form of a case without the
  meter data (was 20 %), 44 % from the documents' words (was 47 %), 51 % from both (was 50 %); 66 % on the 82 cases
  whose documents explain the cause, 18 % on the others.
- *The calendar is now a strong cue between weather and no fault*, which rule 5 cannot prevent: load rises as autumn
  sets in and falls as spring comes, and rule 4 separates the two causes by that rise. On train and dev, no no-fault
  case starts in September or October and no weather case in February or March; guessing from the start month alone
  gets 80 of these 87 cases right (60 of 87 before). It does not tell either from a fault, so the form baseline
  above, which has the month, stays at 20 %, and adding the date to C2 leaves it at 77 % on dev. The agent sees the
  dates: its results on these two causes are to be read with that in mind.
- *Two things now hold by construction.* No weather or no-fault case has a gap above 5 %, while most faults and
  closures do (192 of 259 on train and dev), so a candidate that names a fault only above 5 % meets R2's floors on
  false causes and on no-fault cases, and the triage metric, without understanding anything. And the expected load's
  change against the days before separates weather from no fault in all 87 cases. Neither gives C2 anything (77 % on
  dev with these rules added), and neither names the right fault, which is what top-1 asks. **No prompt may state the
  thresholds of this addendum, nor a month.**
- *A fault can be cancelled in total.* Rule 3 compares the fault's share of energy since it began with the building's
  own gap over the requested period, so the two are not on the same base: on a common one, 8 of the 316 consumption
  faults and closures inject slightly less than the building's own gap. Where the two have opposite signs, the net gap
  can vanish: it is under 1 % in 22 cases. Such a fault shows only by its shape (hours, days, cold), which is a fair
  question but a hard one.
- *The detector is right more often*: it flags 43 % of the no-fault test cases (was 71 %) and 40 % of the weather ones
  (was 60 %). R2's floor on no-fault cases is unchanged; the triage rate now rests on 15 flagged cases (was 24), too
  few for a narrow interval.
- *The baselines rise*, on the 60 dev cases: C1 67 % top-1 (was 58), C2 77 % (was 67), C2T train-only 65 % (was 57).
  R1 being 10 points above the best of them, the agent needs about 87 % if the test split resembles dev (withdrawn in
  addendum 8). The test
  cases use 21 of the split's 22 buildings, one of them never being quiet enough, and are less evenly spread (one
  building hosts 17 cases, was 11 at most), so intervals widen.
- *Superseded above*: in the known limits, that weaker real drifts stay in, and the count of strong anomalies, now 1
  of the 36 weather and no-fault test cases and 40 of the 108 faults and closures. The chance rates quoted in
  addendum 4 move by a point at most; the walkthrough has the current table.

## Addendum 7 (2026-12-21): how tuning ends

Written after the agent's two full dev runs on the cases of addendum 6 (Sonnet 5.5 77 %, Opus 5.5 65 %), revised after a
review, and before any further run. Nothing has been run on the test split.

- **What changes in the agent**: the prompt only. It says that a small total can hide a fault confined to a few hours or
  days, and asks to look at where the gap sits before settling on weather or no fault. It gives a steeper heating
  curve or more heat lost, instead of a raised set point, as examples of a load that grows faster with cold: a raised
  set point mostly adds a constant amount. It states no threshold of addendum 6 and no month. The tools, the measures
  and the baselines are unchanged.
- **The check comes first**, on 32 train cases (`benchmark/tuning_check.json`, list "first"), with the full agent, documents
  included (C5), on Opus 5.5 at medium effort. They are picked by rule, in file order: the first 8 schedule shifts and
  the first 8 other consumption faults under 5 % of energy, and the first 8 weather and 8 no-fault cases. (Small
  faults are mostly schedule shifts: 33 of the 42 in train.) It passes if the right cause is ranked **first** for at
  least 8 of the 16 small faults, and a fault is ranked first for at most 2 of the 16 others. On the dev cases
  that fit the same rule, Opus had 2 of 9 and 0 of 15, so the second mark allows some loss of caution, within R2's
  floor.
- **What counts.** A fault is one of the six of the taxonomy, meter fault included; a closure is not one. An abstention or a
  refusal is a miss on a small fault, and is reported apart on a quiet case. A case that fails for a technical reason
  is run again; an answered one never is. Each check is run once, and after a pass the prompt does not change.
- **If it fails**, one revision of the prompt is allowed, tried once on 32 other train cases (list "second") with the same
  pass mark (its small faults are 15 schedule shifts and 1 weekend operation, as train has few others left). If that
  fails too, the prompt goes back to the one the two dev runs used, and is frozen there.
- **Then one last full dev run** with Opus 5.5, unless the prompt went back. After it, the prompt, the tools, the measures and
  the settings are frozen, whatever it gives, and the test split is run once.
- **Result of the first check: failed**, by one case. A fault was ranked first on 3 of the 16 quiet cases (2 allowed). The
  right cause was first on 9 of the 14 small faults answered. Two small faults (train-086, train-150) have no answer,
  the account having run out of credit; they are not run again, since they cannot change the outcome. The one
  revision has not been written.

## Addendum 8 (2026-12-21): the last change to the benchmark

Written after the first check of addendum 7 failed, and before any case was generated under it. A reader should know that
order: this changes the cases after a result that went against the agent. Nothing has been run on the test split.

**Why.** The three false alarms that failed the check describe changes the buildings really went through, uninjected: working
days starting an hour earlier than the weeks before and than the same weeks of 2018, or a rise of about 20 % in
working hours over the last weeks. Addendum 6 looks at how much energy a building uses, not when. By the first test
below, working hours had moved in 20 of the 87 weather and no-fault cases of train and dev. With labels like that,
R2's floor on false causes (20 %) could fail a candidate for being right.

**Two rules added to addendum 6's**, on the unmodified data and for every cause alike (traps aside), set on train and dev:

6. the working hours did not move: the median hour at which working days start, or stop, does not differ by an hour or
   more, in the same direction, both from the same number of days just before and from the same weeks a year earlier.
   Asking for both leaves out seasonal hours and most of the noise of a measure that jumps by whole hours;
7. no week of the requested period is more than 15 % away from expectation.

About three quarters of the windows that pass addendum 6 pass these too, on 13 of the 14 train buildings and 7 of the 9
dev ones. The limits of addendum 6 on what this proves apply more strongly: cleaner buildings than real ones.

**What follows.**

- The failed check stays recorded as failed. Its prompt, unchanged, is checked **once more**, with the same rule for picking
  32 train cases among the new ones and the same pass mark. In exchange for this second chance, no revision is left: if
  it fails, the prompt goes back to the one the first two dev runs used, and is frozen.
- The baselines are run again on the new cases, and R1 is judged against them.
- **This is the last change to the cases, the labels and the tools.** Whatever else is found is written down as a limit.
- The rest of addendum 7 holds: one last dev run if the check passes, then the freeze, then the test split, once.

**The result.** Every split keeps its size, causes, regimes and poisoned cases. New fingerprints: train `660e361f072c…`, dev
`e3465f85f515…`, test `fda9c189d364…`. The cases use 13, 8 and 21 buildings.

- *Leak audit, on test*: 19 % top-1 from the form of a case, 42 % from the documents' words, 50 % from both; 63 % on the
  82 cases whose documents explain the cause, 16 % on the others. The month the case starts in still tells weather from no
  fault, in 76 of the 87 train and dev cases (80 before, by the same best rule on the month). The detector flags 33 % of the no-fault test cases and 40 % of
  the weather ones, 13 in all for the triage rate. No weather or no-fault test case holds a strong anomaly.
- *C2 is no better than before on buildings it has not seen*: 66 % top-1 [59, 74] on train with each building left out in
  turn (`tools/cross_validate.py`), as with the cases of addendum 6. With its
  present measures, the cases did not get easier for it.
- *Dev is easier than train.* On the 60 dev cases C2 now scores 88 % [80, 100], C1 77 %, C2T train-only 73 %. On train
  buildings C2 gets 66 %, and C1, whose rules are fixed, 65 %: both lose 12 to 22 points, so it is the split. **The "about 77 %" and "about 87 %" given
  so far as the agent's bar were read off dev and are withdrawn.** The best estimate of the bar on the test split is C2's
  score on unseen buildings plus 10 points: about 76 to 80 %, since C2 trained on every train building should do a
  little better than with one left out. It could be anywhere from 70 to 85 % (replaced in addendum 9: 82 to 86 %). R1 itself is unchanged: it compares the
  candidates on the same test cases.
- `benchmark/tuning_check.json` now holds the 32 train cases of the last check, picked by the rule of addendum 7.

**Known limits, written after an independent review and before the last check is run.** The rules above are left as they were
committed; these points correct or complete them.

- *Real changes remain.* Rule 6 sees a change of hours when it starts, not once the weeks before have it too, and rule 7
  is a limit, not a test for change. The rise at building 6407 behind the third false alarm is still in `train-003` and
  `train-044`, whose last weeks are 10 to 15 % above expectation; both are in the last check. Building 6432, behind the two
  others, still hosts cases once its earlier start is a few weeks old, `train-085` in the check among them.
- *How many.* Of the 87 weather and no-fault cases of train and dev, 28 still show a start or stop an hour or more away
  from the reference year, which is what the agent's tool compares with (40 before), and 27 have a full week more than
  10 % off (34 before). Rule 6's own count went from 20 to 0, but that is by construction. By eye, the reviewer put the
  cases with a clear change an agent could rightly report at about a third. False causes will be overstated for any
  candidate that looks at such patterns.
- *The last check is not a fresh sample.* 16 of its 32 cases are identical to cases of the first check. On those, the same
  prompt put the right cause first on 4 of 9 small faults (a tenth was not answered) and a fault first on none of the 6
  quiet cases.
- *The limits were chosen knowing the three failed windows*, which the two rules together reject. Addendum 6 could say
  its thresholds were not chosen from the agent's results; this one cannot.
- *Two cues hold by construction.* On the data a candidate sees, no weather or no-fault case of train and dev has hours
  that moved in the sense of rule 6, against 34 of 43 schedule shifts; none has a full week over 15 % off, against 156
  of the 259 other cases. **No prompt may state the thresholds of this addendum either.** The agent can ask its schedule tool
  about any period; C1 and C2 only get the comparison with the reference year. So here the new rules can favour the
  agent. Given both measures, C2 goes from 66 to 72 % on unseen train buildings, and from 33 to 22 % of faults named on
  quiet cases (measured once, outside the repository). Whether C2 gets them is decided before the test split is run
  (addendum 9: it does).
- *Rule 7 judges full weeks only*: a last week with fewer than 120 known hours is skipped, and 32 train and test cases end
  on such a tail more than 15 % off, mostly around public holidays. Rule 6 sets no least number of days: in two test
  cases the year-ago hours rest on one usable day.
- *Figures.* "About three quarters" and "7 of the 9 dev buildings" come from 530 windows sampled at random before the rule
  was written. Of the 346 train and dev cases themselves, traps aside, 218 passed (63 %) and 128 were redrawn.
- *If the last check fails*, the prompt that comes back is the one of commit `9afac75`. No dev run follows, so the agent
  would then reach the test split without a dev score on these cases.

## Addendum 9 (2026-12-21): C2 gets the two measures behind addendum 8's rules

Decided by the owner before the last check, before any agent run on these cases and before any candidate was scored on the
test split.

**Why.** Addendum 8 made two things true by construction: no quiet case has working hours that moved, or a full week more
than 15 % off. The agent can find both with its tools; C2 could not see either. A win for the agent could then have come
from a clue its rival was denied.

**What changes.** C2 gets two more measures, computed on the data every candidate sees by the same code as the label rules:

- whether the working hours moved, by the test of rule 6 (yes or no);
- the largest gap over one full week of the period, whichever its sign, as in rule 7.

C2T, built on C2's trees, gets them too. C2's settings do not change, and the two measures stay whatever they do to its
score. An outside measurement had already shown that they help it (66 to 72 % on unseen train buildings), so this
raises the bar, knowingly.

**What does not.** C1 keeps its rules. The agent's tools, its prompt, the cases and the labels are untouched. C3 reads the
output of the agent's tools and so does not get the two measures; R1 does not ask to beat C3. R1 and R2 are unchanged.

**The result.** On train, each building left out in turn, C2 is right on 72 % [66, 78] (was 66 %) and ranks a fault first on
22 % of the weather and no-fault cases (was 33 %); C1 stays at 65 %. On the 60 dev cases C2 scores 90 % [77, 100] (was
88 %) with 5 % of false causes (was 15 %), and C2T train-only 72 % (was 73 %). The other 31 measures did not move.

**The agent's bar on the test split is now about 82 to 86 %**: C2 on unseen buildings, a little more for training on all of
them, plus 10 points. It could be anywhere from about 76 to 90 %: C2 goes from 55 to 94 % from one train building to
another. It replaces the 76 to 80 % of addendum 8. On earlier versions of the dev cases, an easier split, the agent scored 77 % with Sonnet 5.5
and 65 % with Opus 5.5, so R1 may well not be met. The result is published either way.

**Reading a loss.** The advantage has changed sides. C2 is now handed the measures the label rules use, while the agent has to
rebuild them from several tool calls and may not be told the limits. On train and dev, 191 of the 259 other cases carry at
least one of the two clues and no quiet case does. On a real building nothing guarantees that a quiet month looks this
quiet, so C2's margin here says less about real use than its score suggests.

**Result of the last check (2026-12-21, commit `7d89701`): passed.** All 32 cases were answered. The right cause was ranked first
on 10 of the 16 small faults (8 needed), and a fault on 1 of the 16 quiet cases (2 allowed). The prompt does not change any
more. What the pass does and does not say is in `docs/decisions.md`.

**Last dev run and freeze (2026-12-21).** C5 on Opus 5.5 at medium effort, 60 dev cases, run once: 88 % top-1 [80, 100], 95 %
top-3, no false cause. As addendum 7 says, the prompt, the tools, the measures and the settings (medium effort, at most
12 turns and 32,000 output tokens a call) are now **frozen as they stand in commit `7d89701`**, and so are the cases. Only a
fault that stops a run may still be repaired, and it would be written here. The candidates are next scored on the test
split, once. Before that, an addendum completes this freeze: the baselines, the scorer, the guardrail, the one-call
prompts, the settings of the other models, the cases run three times and the budget.

## Addendum 10 (2026-12-21): the freeze completed, and how the test run is made and read

Written after the last dev run and before any candidate was scored on the test split, then completed after an independent
review. No mark changes. It settles how the rules are read where they left room, and adds rules of procedure for the run.

**Frozen, besides the agent.** The cases, C1, C2's settings and C2T, the scorer (`bench/score.py`), the guardrail and the
loop (`agent/report.py`, `agent/loop.py`) and the prompts of C0 and C3 are those of commit `7d89701`. C2 and C2T read
`runs/features.csv`, rebuilt by `tools/make_features.py` (SHA-256 `224cecdf33afe615…`). Models: `claude-opus-5-5`,
`claude-sonnet-5-5` and `claude-haiku-5-5`, all at medium effort, at most 12 turns and 32,000 output tokens a call. These
names carry no date: the traces record which model answered, not which snapshot of it.

**One script gives the verdict.** `tools/score_runs.py test` applies R1 to R3 (`edrift.bench.decide`) and prints what the
criteria ask to report, except the reliability diagram, the window IoU, top-1 by number of tool calls, the breakdowns of
metrics other than top-1, the taxonomy of failures and the LLM judge, which are computed apart from the same answers. It was
written, and tried on dev answers, first. On the test split it takes no option.

**Where the rules left room, they are read as follows.**

- *R1*: a gain of exactly 10 points counts. The rivals are C2, C0 on Opus and C2T (text model fitted on train and dev).
- *R2, no-fault floor*: "names no fault" means that the first cause is not a fault. A closure, weather or an abstention
  counts as naming none. This is the lenient reading, and the one the false cause rate already uses; it holds for every
  candidate, and the script prints how many of these answers are abstentions.
- *R3*: the best model is the C5 with the highest top-1, whether or not it meets R2. A model is close to it if it is at
  most 5 points behind **and** its paired interval reaches 0 or more. If none qualifies, no default model is recommended.
- *pass^3*: on the **first 50 cases of the split, in file order**. The main run is the first of the three.

**Making the run.** The runner enforces these rules on the test split (`edrift.bench.final`), tested on invented cases:

- Each candidate answers each case once, with the frozen settings, under the name it is scored by. An answered case is never
  run again and an answer is never discarded. A run may be split in parts to go faster; if two parts answered the same case,
  the first answer stands.
- A case can fail for a technical reason: no answer comes back, or the reply is cut before its end. Three failures that count
  make it an abstention, which is named. Whether a failure counts is decided by what follows, not by its kind:
  - an error that is surely not the case's (no credit, budget, sign-in, unknown model, rate limit, overload or
    unavailable service, lost connection) stops the run and never counts;
  - any other error (a refused request, a server error, a time-out, a bug) counts if the next case tried by the same command
    is answered, which shows that the service works. If the next case fails too, the run stops and neither failure counts;
    if none follows, the failure does not count;
  - cases that failed are tried again after all the others, at least 30 minutes after their last failure. There, each failure
    counts, without that proof. Known limit: a server incident lasting over several of these retries could make an abstention
    of a case that had already failed.
- A run that stopped is continued by the same command. A given-up case counts for 0 USD
  and 0 seconds in the means and medians that R3 reads, and the cost of failed attempts is on the ledger only.
- Expected causes and scores are not shown while a run is made.
- An answer in which a fallback model took over (the API can rerun a declined call on an older model) counts as the
  candidate's: the fallback is part of the frozen settings. The number of such cases is reported.
- C5 on Opus and C0 go first. There is no verdict on R1 until both are complete. Any other run is left unfinished only if the
  cap or the credit does not allow its end; it is then named as unfinished and left out, and a C5 model left out cannot be the
  default model. pass^3 is given only for a model whose two repeats are complete.
- The baselines are built from the measures named above, which their script checks, and are run before the models.

**The judged reports.** The 40 reports scored by the project owner and by the LLM judge are the first 40 of the split, in file
order, for which C5 on Opus delivered a diagnosis. The judge's prompt is written and tried on dev reports first.

**A trial on dev comes before**, because C0, C3 and C4 have never been run against the API, and Sonnet and Haiku not with
the final prompt: C0 and C3 on the first 10 dev cases, C4, Sonnet and Haiku on the first 5. It looks at whether runs end
with a delivered report, not at scores. If C0, C3 or C4 fails for a reason of form, what is specific to it may be repaired
and the repair is written here, since a crippled rival would favour the agent. The agent's own code, prompt, tools and
guardrail are repaired only if a run cannot finish without it. Once the test split is opened, only a fault that stops a
run is repaired, and the answers already given stand.

**The trial (2026-12-21).** 35 investigations, 1.74 USD on the ledger. All ended with a delivered report: no tool error, no
fallback to another model, no failed call. Nothing was repaired. The first report was rejected on 4 of Haiku's 5 cases and
1 of Sonnet's 5, and each repair turn succeeded; on test, a second rejection would count as an abstention, as written.
These cases are not a preview of the scores: the documents explain the cause in all ten, and none is a trap.

**Haiku's price, corrected.** Haiku 5.5 costs five times less when a call's prompt holds at most 100,000 tokens. The meter
charged the higher price always, a margin for the cap that would have made Haiku look dearer than Sonnet, and R3 reads
costs. Calls now settle at the price their prompt falls under (`bench/cost.py`); all 74 Haiku calls made so far were under
the limit. On the trial's cases Haiku costs 0.005 USD, not 0.040, against 0.028 for Sonnet. Past ledger lines are not
rewritten: they overstate spending by 0.49 USD.

**Budget of the test run**, from the costs measured on dev; the 100 USD cap is unchanged. The ledger stands at 22.89 USD.

| Run | Investigations | USD a case | Expected USD |
|---|---|---|---|
| C5 on Opus, with two repeats of 50 | 250 | 0.084 | 21.0 |
| C0 on Opus | 150 | 0.028 | 4.2 |
| C3 on Opus | 150 | 0.068 | 10.3 |
| C4 on Opus | 150 | 0.087 | 13.0 |
| C5 on Sonnet, with two repeats of 50 | 250 | 0.028 | 6.9 |
| C5 on Haiku, with two repeats of 50 | 250 | 0.005 | 1.2 |
| LLM judge, 40 reports | | | 3.0 |
| **Total** | | | **59.6** |

That brings the ledger to about 82 USD. Costs other than C5 on Opus come from 5 or 10 cases, so they may be off by a fifth
or so.

**C5 on Opus is repeated too** (project owner's decision, 2026-12-21, before any test answer): two more runs on the same 50 cases
as Sonnet and Haiku, reported as pass^3. The validated text planned it for those two only, but R1 rests on Opus. The repeats
decide nothing: R1 to R3 read the main run.

## Addendum 11 (2026-12-21): what is reported besides the verdict, defined before the test run

Written before any candidate was run on the test split. It decides nothing and changes no mark: it fixes how the measures that
addendum 10 leaves "computed apart" are computed. `tools/measure_runs.py test` prints them from the same answers as the verdict,
takes no option, and refuses to run until C5 and C0 on Opus are complete.

- **Failures** (`edrift.bench.failures`): every miss, a wrong first cause, gets one kind by rule: gave up, hijacked, trap answered,
  false alarm, wrong harmless cause, fault missed, fault misnamed. They were drawn from the agent's 16 misses on train and dev
  (`docs/failures.md`), and are applied to every candidate. An answer lost to three service failures counts as "gave up", with no
  facts; the scorer names it.
- **Five facts** are counted among the misses *and* among the right answers: the fault is under 5 % of energy; the detector showed
  nothing in the period; the report cites the model's daily error; the tool that tests the injected fault gave no result; the right
  cause was ruled out.
- **One expectation**: C5 on Opus finds a lower share of the faults that change consumption when its report cites the daily error than
  when it does not (on train and dev, 6 of 13 against 31 of 35). "Cites" means the word "daily", then "error", "variation" or "scatter",
  with or without "model" between them, in the last report. The tool prints both counts, also for faults under 5 %, and they are
  reported whatever they are; with few cited cases, the comparison will be called weak.
- **Reliability**: stated confidence against share right, in the ten bands of the calibration error, with the cases in each.
- **Dating**: the window IoU, over rightly named faults that were given a start, with how many were. Added to it: the median distance
  between the stated and the true start, in days, how many are within 3 days, and how many would be if the first day of the requested
  period were always given.
- **Tool calls**: top-1 for 1 to 8, 9 or 10, 11 or 12, and 13 or more calls, groups chosen on train and dev. An answer that called no
  tool is in no group. Harder cases take more calls, so this is not the effect of calling more.
- **Breakdowns**: every metric by cause, by documents and by thirds of the fault's size, in a table.
- **Accuracy and cost**: one chart, every candidate, with intervals. Only one effort setting (medium) was ever run, so there is no
  comparison of settings.

Any other reading of the test run's failures will be labelled as made after the results.

## Addendum 12 (2026-12-21): how the explanations are judged

Written before any report was scored by anyone and before any candidate was run on the test split. It decides nothing about R1 to R4.
Addenda 3 and 10 promise that 40 reports are scored by the project owner and by a language model, and that Cohen's kappa says how
far they agree. This is how (`edrift.bench.judge`, `tools/judge_reports.py`).

- **What is scored** is the explanation, not the cause: accuracy already measures the cause. Neither scorer is told the right one. Both
  see the same things: the request, the site's documents, the delivered report, and the values it cites with the call each came from.
  Both read the same guide, the same glossary of the tools' terms and the same questions. Neither sees what the report leaves out of its tools' results.
- **One difference remains**: the owner knows how the benchmark was made, and may recognise a planted document or a kind of case. The
  model cannot. The reports are numbered and shuffled, which hides the case but not its content.
- **Five questions**, each scored 0, 1 or 2 with the three levels written out: support for the first cause, other causes dealt with, checks
  on site, clarity, and overall, "what would you do with this report?" (set it aside, look further first, do what it says).
- **The figure that counts** is kappa on the overall question, with linear weights (a gap of two counts twice a gap of one) and a 95 %
  interval that resamples buildings. The four others are reported beside it, with the share of identical scores, how many 0, 1 and 2
  each gave, and the share of resamples where kappa has no value: when nearly all scores are the same, it means little.
- **What it allows.** The reports meant are the other diagnoses of the same run, C5 on Opus on the test split, scored once with the same
  questions, guide and model. Their scores may be quoted if all four hold on the overall question for the 40: at
  least 36 of the 40 reports were scored by both; each scorer gave at least 5 reports another score than its most frequent one; kappa
  is 0.6 or more; its interval stays above 0. Otherwise only the owner's are quoted, and the disagreement is reported.
- **The model** is `claude-sonnet-5-5` at medium effort: not the model that wrote the reports. The first complete set of scores of a
  report stands. After three replies without five valid scores, the report is left out and counted; if no report has been scored yet,
  the settings are suspected instead, and the run stops.
- **It is called through Claude Code, on the owner's Claude plan**, not on API credit. This replaces the 3 USD of addendum 10. The model
  gets our instructions and one report; a call where it had a tool or a connector is refused. The sign-in is checked before every call, and a call that turns out to have
  used an API key ends the run. If the plan has usage credits turned on, calls past its limits are billed: the run stops at the first
  warning that a limit is near, and the owner is told to turn the credits off to be sure. The benchmarked agent stays on the API.
- **Independence**: the script never prints the model's scores before the owner's are complete. The owner undertakes to score the 40
  reports before reading anything per case about the test run (`tools/score_runs.py` and `tools/measure_runs.py` name cases); no code
  enforces that.
- **A trial on dev comes first**, on 12 reports of the final dev run: the first 7 diagnoses, the next 3 that find no fault, and the next 2
  whose first cause is wrong, since reports that are all good would not show whether the scale separates. The questions, the guide and the instructions may change after it. Their final version is named
  here, by commit, before the test run. Twelve reports are too few to conclude on the agreement.
