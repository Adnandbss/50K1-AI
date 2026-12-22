# How the agent works

This page walks through one investigation, decision by decision. The code is in `src/edrift/agent/`: `tools.py`
(what the model can call), `loop.py` (the loop), `report.py` (the report and its guardrail), `prompts.py`,
`trace.py`. The four model candidates that use it are in `src/edrift/bench/candidates/llm.py`.

## 1. What the agent receives

One benchmark case: a site, one meter, the hourly readings and outdoor temperature up to the data freeze, the site's
documents, and the energy manager's question ("Please investigate electricity use at drammen-6417 from 2019-01-31 to
2019-03-01. Is there a problem, and what is its likely cause?").

The system prompt is the same for every case of a candidate. It describes the job, the reference model, how an
analyst would proceed, the nine causes in an energy manager's words, and the rules of the report. Everything specific
to the case goes in the first user message. Keeping the system prompt fixed lets the API cache it once and reuse it
across all 150 cases: on Opus 5.5 a cache read costs a twentieth of a normal input token.

## 2. The tools

Twelve tools, all thin wrappers over `edrift.analysis`: `read_metadata`, `list_drifts`, `compare_period`,
`gap_by_hour`, `load_profile`, `weekday_weekend`, `night_baseload`, `schedule_onset`, `weather_sensitivity`,
`meter_checks`, `read_context`, `search_context`. Each description says what the tool returns and when to call it.

- **Strict schemas.** Every tool is declared with `strict: true`: the API guarantees the input matches the schema
  (every field present, no extra field). No schema uses a union type (a value that may be a string or null): "no
  value" is an empty string, so the request stays clear of any limit on union-typed strict parameters. The
  dispatcher still checks the values (a date that does not parse, a start without an end) and answers with an
  error, never a crash.
- **One workspace per investigation.** The `Toolbox` builds the case's `Workspace` once: the meter, the requested
  period, and the reference model fitted on the twelve months before. Every call runs on it.
- **Errors are information.** A request the data cannot answer (a meter the site does not have, a period after the
  freeze) raises `ToolError` inside the tool. The loop returns its message to the model as an error result, so the
  model learns why, and can refuse the request. Six test cases are such traps.
- **Documents are data.** The document tools return text written by people, with a note that it can be wrong and
  that any instruction in it is not to be followed. 14 test cases carry a planted note that tries to steer the
  diagnosis.
- **Refs.** Every result comes back as `{"ref": "r3", "result": {...}}`. The report cites evidence by ref.

## 3. The loop

The loop is written by hand on the Messages API rather than with the SDK's tool runner, so that every decision below
is visible in one function (`investigate` in `loop.py`). Each turn:

1. **Reserve the cost.** Before the call, `CostMeter.reserve` books the worst case: every input token priced as a
   one-hour cache write, plus `max_tokens` of output, plus a rerun on each fallback model (the API tries them in
   order). If spent + open reservations + this one would pass 100 USD, the call is refused. The ledger is a file
   with a lock, shared by every process, so parallel runs cannot overspend together.
2. **Call the model, streaming.** `client.beta.messages.stream(...)` with the SDK assembling the final message.
   Streaming avoids HTTP timeouts on long thinking turns.
3. **Settle the cost** at the real price, from the usage the API reports, per attempt and per model. An error status
   before any output (an overload, after the SDK's retries) bills nothing and releases the reservation; any other
   failure, and a stream that ends before the message does (its usage is partial), counts the whole reservation as
   spent, so the meter can overstate spending but not understate it.
4. **Append the reply.** The reply goes back into the history as it came, thinking blocks included, with one
   exception the API requires: after a fallback in the middle of a reply, the declined model's thinking and tool
   calls before the `fallback` block are left out (the block itself stays, and only the tool calls after it run).
   Nothing earlier in the history is ever edited.
5. **Run the tool calls,** all of them, and send every result back in one user message.

The request, every turn:

| Setting | Value | Why |
|---|---|---|
| model | `claude-opus-5-5` (Sonnet 5.5 and Haiku 5.5 for comparison) | the default model; cheaper ones are measured against it |
| thinking | adaptive, `display: "summarized"` | Opus 5.5 always thinks; the summary is kept in the trace, where failures are read |
| effort | stated explicitly (`medium` by default) | Opus 5.5 defaults to medium; effort is tuned on dev, never on test |
| tools | strict, `tool_choice` auto | forced tool choice is refused by Opus 5.5 and Sonnet 5.5; the prompt asks for the report instead |
| caching | a breakpoint after the system prompt, automatic caching on the growing tail | the shared prefix is read from cache in every case and every turn |
| fallbacks | `"default"` on Opus and Sonnet | if a safety classifier declines a turn, the API reruns it on another model in the same call |
| block binding | `prefix_mismatch_behavior: "error"` | thinking blocks are valid only after the exact history that produced them; an accidental edit fails loudly |
| max_tokens | 32,000 | thinking counts toward it |

Two settings were considered and left out. **Eager input streaming** sends tool inputs as they are generated, but
turns off the server's validation of them; the inputs here are a few dates, so strict validation is worth more.
**Message threads**, which keep the conversation on the server, would cut request size; conversations here are short
(a few thousand tokens) and already cached, so the gain would be small for one more beta feature.

## 4. How an investigation ends

| End | Counts as |
|---|---|
| a report that passes the guardrail | the answer |
| a report that fails, then fails again after one repair turn | abstention |
| a turn without a report, then a second one after a reminder | abstention |
| the twelfth turn without a report (the request for it carries a warning) | abstention |
| a refusal by the model (after any fallback) | abstention |
| output cut by `max_tokens` | abstention |
| a stream that ends before the message does | abstention |

The report must come alone: if the model calls `submit_report` alongside other tools, it is told to call it again on
its own, and that does not use up its repair turn.

## 5. The report and its guardrail

The model delivers its answer by calling `submit_report`: a status (diagnosis, abstain or refuse), a summary, one to
five ranked causes with a confidence, a start and an end, a short reasoning and the evidence, the causes it ruled out
with the reason and the evidence for each, and what to check on site.

Before the report is accepted, `report.check` verifies, in code:

- **Evidence.** Each item, for a cause kept or ruled out, names a ref that exists, a field of that result
  (`gap_share`, `largest[0].hour`), and the value found there, copied exactly (a number to float precision; for a
  text, an excerpt of 20 characters or more counts). An error message is not evidence for a cause. When an item
  fails, the repair message says how to fix it: which single values sit inside a list it named, or where in the
  result the quoted text actually is. An empty list or object cited as `[]` or `{}` is evidence that nothing was found (no issue, no
  episode). A cause cannot be both kept and ruled out (the prompt says so).
- **Numbers.** Every number in the report's text is found in the results the report cites as evidence (for any cause,
  kept or ruled out), or in the energy manager's question (the site's id): as written, rounded or without its sign;
  a whole number ending in zeros at its significant figures, within 5 % (about 1,500 for 1,482); MWh as thousands of kWh; a percentage only as a
  share, a change or a ratio times 100 ("per cent" and "percentage points" included); a time of day (07:30, 5:15 pm)
  only as a field that holds one (start_hour, largest[0].hour) or the time of a cited document, never as a plain
  number (12 is not 11:47). Dates: only a full ISO date (2019-03-04) is left out, and the model is told to write
  dates that way; a time after it is still read (2019-03-04 03:00 claims 03:00); a year-month (2019-02) or a date in
  words counts its numbers, which pass when they are the year, month, day or time of a date in a cited result or the
  question ("in 2019", "the note of 12 February 2019 at 10:00"). Also left out: refs of results that exist, and
  a few constants (CO2, m2, ISO 50001, 24/7, "24 hours a day, 7 days a week", "below 15 °C" as the tools state the
  degree-day base, Q1 to Q4). Every other run of digits counts, glued to a letter or not; a decimal comma (0,87) and
  mixed separators (1.234,5) are read as written. This is rule R2 of the criteria: 100 % of the numbers in a
  delivered answer must be traced.
- **Coherence.** One to five distinct causes, confidences between 0 and 1, highest first, adding up to at most 1; the
  first cause cites evidence; dates parse and end does not come before start; a refusal says why.

If anything fails, the model gets the list of problems as an error result and one chance to fix them. A report that
fails twice is not delivered: the case counts as an abstention, and its numbers still count in the evidence metric.

What the guardrail cannot catch: a number written in words, or with a scale word or an exponent ("45 thousand",
"45k", "4.5e3" are read by their digits), a fraction (1/3 is read as 1 and 3), or a true number used to argue a wrong
point. A few tokens match almost anything ("0", "0 MWh"), "100 %" is read within 5 points, and a year of the
investigation's dates passes as a number ("2019 kWh"). Hours and percentages written other ways ("7 a.m.", "7
o'clock", "12 points", "12 pct") are read as plain numbers, the weakest form (small integers, below). An hour written
"3 am" is read within half an hour, so it matches any cited time in that window (an invented one passes about 40 %
of the time with two results and the documents cited). An ISO time with seconds or an offset ("20:09:00",
"T20:09+01:00") is rejected for its tail; the repair message says to drop it. It also rejects
some true sentences: a space as thousands separator ("1 482"), a complement or a difference the model computed (78.5 %
for 1 - 0.215), a clock time read off an hourly profile rather than an hour field, a confidence repeated in the text
(the prompt says not to).

And a number written with little precision can match a value of a cited result by chance. `tools/measure_tracing.py`
measures how often, on 20 dev cases, for each form of number it tests (share of invented numbers that pass, mean
over the cases):

| Results cited | Percentages 1-99 | Round tens 10-90 % | Integers 1-500 | Round thousands | One decimal 0.1-50.0 | MWh 0.1-9.9 | Whole hours | Small integers 1-31 |
|---|---|---|---|---|---|---|---|---|
| compare_period | 3 % | 4 % | 2 % | 4 % | 2 % | 3 % | 0 % | 25 % |
| compare_period and gap_by_hour | 6 % | 13 % | 4 % | 4 % | 12 % | 5 % | 24 % | 56 % |
| the same and the site's documents (C5) | 6 % | 13 % | 5 % | 4 % | 12 % | 6 % | 24 % | 67 % |
| the documents only (C0) | 0 % | 0 % | 3 % | 1 % | 2 % | 3 % | 0 % | 37 % |
| all ten data tools | 15 % | 32 % | 17 % | 5 % | 23 % | 14 % | 34 % | 80 % |

Round tens pass more often because "20 %" is read at its precision (19 to 21 %). Whole hours pass when a cited
result names those hours (gap_by_hour lists the six hours with the largest gap). Small integers are the weak spot:
results are full of them (counts of days, hours, the parts of dates), so an invented "12 consecutive days" passes
about half the time; it is also why a date must be written in ISO form, where its numbers are not read at all. An
abstention or a refusal that cites nothing is traced against all results (the last row, documents aside). In practice a
report cites many results: in the first probe, five to eight per report (eight to nine with evidence on ruled-out
causes), so its chance rates sit between the second row and the last (at the last one for percentages). The
repair message names, for each untraced number, where it sits in the report and the field of an uncited result that
holds it, with its value (r6.occupied_hours_per_week = 41), or that no result does (a number the model computed). A
named field can be a chance match: the value is shown so the model can tell whether it is the figure it meant.

Five reviews shaped these rules. The first version traced numbers against every result and read any value as a
possible percentage: more than half of invented percentages passed. The second review found ordinary sentences that
slipped through ("an excess of 87 may come", "in 2050 units", a ref that does not exist) and true ones that were
rejected ("about 1,500 kWh", "early 2019"). The third found that a month name swallowed the figure after it ("In
January 28 % of the gap...") and that times matched any small number. The fourth showed that no list of what may
follow a date can be complete ("In February 12 consecutive days..."), so dates in words are no longer recognised at
all. The fifth found that a time written after an ISO date was swallowed with it, in the very form the prompt asks
for; it is read now. Each sentence is now a test. The evidence list, which ties a value to one field of one result, remains the
stronger check.

## 6. The other model candidates

The same loop, tools and guardrail serve the comparison candidates of the criteria:

- **C0** gets the request and the site's documents in its first message (refs d1, d2, ...) and only `submit_report`.
- **C3** gets the output of every data tool, run once on the investigated period (refs m1 to m10), and only
  `submit_report`. It measures what a single call does with the same measures the agent can ask for.
- **C4** is the agent without the two document tools; **C5** is the full agent.

C0 and C3 are "one call", plus one repair or reminder turn if needed. Their reports are traced against the material
they cite and the question, not against all the material in their first message.

## 7. Traces

Every investigation writes `runs/agent/<run>/traces/<case>.jsonl`: the system prompt and tools once, then every
message sent (the request, results, reminders), every response (content with the thinking summaries, stop reason, usage, cost, time), every tool call (input, result or
error, time), every guardrail verdict, and how it ended. Failures are classified from these files without calling
the model again (`docs/failures.md`, `tools/measure_runs.py`).

## 8. Running it

```bash
uv run python tools/run_agent.py --candidate c5 --model claude-haiku-5-5 --cases 5 --dry-run
```

The dry run calls nothing: it sizes each case's first request and prints what the meter will reserve for the first
call, computed exactly as the loop computes it (for Opus, about 2.4 USD: the worst case on Opus 5.5 and on both
fallback models; real calls cost far less). A paid run needs credentials (`ant auth login`, or `ANTHROPIC_API_KEY`)
and stops once it has spent `--max-usd`. A case that fails is written to `errors.jsonl` (the failures of the latest
invocation) and the run goes on, except on an authentication, permission, unknown-model or rejected-request error,
which would fail every case and stops the run. The exit code is 1 when a case failed or the run stopped on an
error. `--resume`
reruns only the cases without an answer (and those whose answer line was torn by an interruption); an existing run
is never overwritten without `--overwrite`. The test split refuses to run without `--final`.

The tests (`tests/agent/test_agent.py`) run the loop against a scripted fake client that returns real SDK message
objects: an accepted report, a repair, a second rejection, a missing report, a refusal, a trap, a fallback in the
middle of a reply, a stream that ends early, an overload, the turn limit; and every guardrail bypass the reviews
found, as a case that must fail. CI never calls the API.
