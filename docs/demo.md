# Demo page

`demo/` is a public page that replays recorded work of the agent. It calls no model, no server and no tracker, so it costs nothing
to visit and shows the same thing to everyone.

## Who it is for

| Visitor | Time | What they should leave with |
|---|---|---|
| Technical recruiter | 30 seconds | An AI agent finds why a building uses too much electricity, and it is properly tested |
| AI product manager | 3 minutes | It accepts a good reason, ignores a planted order, refuses to guess, and is once wrong and too sure of itself |
| Agent engineer, forward-deployed engineer | 10 minutes | The checks, the figure rule (to try on the page), the split of the cases, the pass mark |

## The idea

One day of readings is one card, cut along the use of each hour. A year is a block of 364 cards. The agent's checks are things
one can do with a block of cards: pull out the last month, sort by weekday, put the weekends side by side, look at them from the
front. Scrolling moves the cards; the reader sees the evidence instead of being told about it.

Red means above the expected use and blue below it, and neither is used for anything else.

## Rules the page keeps

1. **It says that the faults were added.** The readings are real. We added a fault, a harmless cause or nothing, and wrote the
   building notes. The first screen says so.
2. **It shows practice results as such.** The agent was tuned on these 60 cases, it is level with machine learning, and the final
   test has not been run. The page says all three beside the score.
3. **One of the five cases is a wrong answer**, given with 80 % confidence.
4. **A sentence that stops being true stops the build.** Most figures are read in the data, and most of those typed by hand are
   tied to their source in `demo/tests`. The description of the pass mark and of the rule's limits is not: it follows `docs/`.
5. **The figure rule on the page is the agent's.** It is a TypeScript copy of `edrift.agent.report`. Both sides are tested on the
   same examples, which the Python rule wrote.
6. **It works without 3D, without motion and without JavaScript.** The same story, with flat drawings or none.

## What is published

`tools/export_demo.py` writes `demo/src/data`, from closed lists of fields (`edrift.bench.demo`): five investigations, the 52
weeks of hourly readings behind each, and the first answer of three methods on the 60 dev cases. The model's own notes, the
prompts and the request ids never leave the trace. The readings come from a public set under CC BY 4.0; `demo/src/data/README.md`
gives the source and what was changed.

## Designs that were turned down

- **The building at night**, hours drawn as lit windows: nearly blank in three cases of five, and a lit window reads as "someone is in".
- **The marked case file**, an exam paper with our corrections in the margin: accurate, and as lively as a PDF.
- **Round charts, a street of buildings, an exam hall, a sentence whose figures turn**: four moving prototypes. The round charts were
  taken further, then set aside when the page was started again from the cards.

## Checked, and not checked

Checked in Chrome on 2026-12-24: widths from 320 to 1440 px, keyboard path, reduced motion, no 3D, no JavaScript, loss of the
graphics context, nothing redrawn at rest. Lighthouse gave 100 for accessibility the day before.

Not checked: Safari, Firefox, a real phone, a screen reader, a slow network, and the 30-second test on people who do not know the
project.
