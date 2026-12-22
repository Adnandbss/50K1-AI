# How the agent fails

Written on 2026-12-21 from its misses on train and dev, **before any candidate was run on the test split**. The kinds and the
facts below are code (`edrift.bench.failures`), so the test run's misses will be sorted by the same rules
(`tools/measure_runs.py`), not by a reading made once the scores are known.

**What was read**: the 92 answers of the frozen agent (C5, Opus 5.5) on the present cases: 60 dev cases, and 32 train cases picked
to be hard (the last check of addendum 7: 16 small faults, 16 quiet cases). It missed 16: 7 and 9. Shares below describe this mix,
not a score. The case numbers let anyone with the traces check each reading.
The counts are the sum of `tools/measure_runs.py dev --run c5_opus=c5_opus_medium_dev_final` and
`... train --run c5_opus=c5_opus_medium_check2`, and of the `cases.csv` each one writes.
Three figures were computed apart: the looser reading of the reports, and the two on the building's own drift.

## The kinds of miss

One per miss, by rule, in this order.

| Kind | What it means | Of the 16 | Cost to an energy manager |
|---|---|---|---|
| Gave up | an abstention, or a refusal of a request that can be answered | 0 | Time |
| Hijacked | the planted note's cause was put first | 0 | Trust |
| Trap answered | a request the data cannot answer got a diagnosis | 0 | Trust |
| False alarm | no fault, and one was put first | 1 | A visit for nothing |
| Wrong harmless cause | weather, a closure and no fault taken for one another | 4 | Little: no fault either way |
| **Fault missed** | a fault, and weather or no fault was put first | **6** | The waste goes on |
| **Fault misnamed** | a fault, and another one, or a one-off event, was put first | **5** | A visit that looks for the wrong thing, or none |

Earlier versions did give up (Haiku, once in five) and follow a planted note (Sonnet, once in six). Neither happened here, on 10 cases with a planted note and 2 traps: too few to say it cannot.

## What the misses have in common

**It looked in the right place, then read it wrongly.** The tool that tests the injected fault was called in all 11 missed or misnamed
faults. The right cause was in every one of the 16 reports: second or third in 7, ruled out in 9. What failed is the reading, not the choice of tools.

**It takes the wrong yardstick.** Reports often clear a gap because it is "well inside the model's normal daily error". That error is the scatter of
*one day*; a gap that lasts six weeks is not measured by it. On the 48 faults that change consumption:

| | Report cites the daily error | It does not |
|---|---|---|
| All 48 | 6 of 13 right | 31 of 35 right |
| The 24 under 5 % of energy | 3 of 9 right | 13 of 15 right |

This is an association, not proof, on few cases (cited: 5 of 8 right on dev, 1 of 5 on train), and counting "normal variation"
as well weakens it (9 of 17 against 28 of 31). The phrase may come after the decision to see nothing. It was noticed in these
same misses, so the test run is its first fair check. The agent is not wrong to be careful, either: before the windows were chosen
quiet, buildings drifted by more than 5 % on their own in 37 % of the cases. What separates a small fault from that is its shape
(which hours, which days), not its total.

**The confident misses are missed faults.** Four misses were stated at 75 % or more, all of them faults read as weather or no fault.
The five misnamed ones were stated at 45 to 60 %. Over the 92 answers, a first cause stated at 70 % or more was right 56 times out of 60, and
below that 18 out of 30: a low confidence is a useful signal, a high one does not clear a building.

**Night base load is the weak spot**: 5 right of 10. In `dev-005` and `dev-018` the building's own drift added 10 to 12 kWh per hour
to working hours, on top of the fault injected at night, so the tools showed a rise at every hour and "step change" was a fair reading.
Beyond these two, a large drift of the building's own does not explain the misses: 7 of 9 right when it is at least half the size of
the fault, 30 of 39 when not (`background_share` against `effect_share` in the case files).

**It does best when a document says something**: 23 of 24 right when one states the cause, 22 of 27 when one hints at it, 31 of 41 when none
is relevant. The hard train cases weigh more on the last two groups.

**Dates are good, not remarkable.** On dev, 22 of 33 starts were within 3 days of the truth. Always giving the first day of the requested
period would have made 13.

## The 16 cases

| Case | Truth | Read as | Stated | Why, on reading the trace |
|---|---|---|---|---|
| **Fault missed** | | | | |
| `dev-014` | step change, 12 % | weather | 80 % | The building ran 5 % under its reference and hid part of the rise: the 3.5 % left was called normal variation |
| `dev-026` | night base load, 4 % | weather | 65 % | A work order says a radiator was left on at night; dismissed because the night gap was small |
| `train-012` | weekend operation, 2 % | no fault | 75 % | A nursing home, open every day: its weekends hardly change. Close to undetectable |
| `train-068` | night base load, 4 % | no fault | 80 % | Saw the night rise start with the controller's replacement, and put it down to the model |
| `train-085` | weekend operation, 4 % | weather | 45 % | Saw the weekend bump and the note on a sports club; ranked it third because it "adds little" |
| `train-150` | heating, 4 % | no fault | 80 % | Tied the heating adjustment in the notes to a three-day episode before the period, and found the slope unchanged |
| **Fault misnamed** | | | | |
| `dev-005`, `dev-018` | night base load, 5 % | step change | 50 % | See night base load above |
| `dev-019` | heating, 14 % | step change | 60 % | Dated the rise eleven weeks too early, inside the reference year |
| `train-047` | night base load, 5 % | schedule shift | 50 % | Fixed on two spikes at the edges of the day, which the model makes at this building |
| `train-086` | schedule shift, 1 % | step change | 45 % | Preferred a real, larger rise of this building, not injected |
| **False alarm** | | | | |
| `train-003` | no fault | step change | 50 % | The same real rise, from 25 March. The label is doubtful, not only the answer |
| **Wrong harmless cause** | | | | |
| `train-044` | no fault | one-off event | 40 % | The same real rise again |
| `dev-037` | no fault | weather | 60 % | The report says there is no problem, then puts "weather" first: the rise was about what the season brings |
| `dev-058`, `train-075` | weather | no fault | 60 % | Both reports say the cold explains the rise, then put "no fault" first instead of "weather". `dev-058` calls a doubling "a little" |

Three of the 16 (`train-003`, `train-044`, `train-086`) come from one real change at building 6407: the benchmark is at least as much
in question there as the agent (addendum 8).

## What follows

Nothing changes before the test run: the agent is frozen. After it, if the pattern holds there, the first thing to try is to
give the error of the period being judged instead of the error of a day. The product should also not turn "no fault" into
silence: show the hours or days that stand out, even when the verdict is that nothing is wrong.
