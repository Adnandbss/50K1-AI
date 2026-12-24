# Demo page

A year of meter readings as a block of cards, and an agent that takes it apart to find a fault. Nothing runs live: the page is
static and calls no model, no server and no tracker. The design and its rules are in `docs/demo.md`.

```bash
npm ci --ignore-scripts
npm run dev      # work on it
npm test         # data, figure rule, our sentences, the page without JavaScript
npm run build    # writes dist/, with the text already in the HTML
npm run preview  # serves dist/ on port 8793
```

`SITE=https://... npm run build` adds the public address and the picture for shared links. Without it, search engines are asked
not to list the page. Add `?flat` to the address to see the version without 3D.

| File | Role |
|---|---|
| `src/data/` | Written by `tools/export_demo.py`. Never edited by hand |
| `src/engine.ts` | The cards, in WebGL 2 without a library: places, camera, light, words printed on the table |
| `src/story.tsx`, `src/words.ts` | The first case, step by step, then the 60 cases |
| `src/cases.ts`, `src/cases-view.tsx` | The four other cases; a claim that is no longer true stops the build |
| `src/rule.ts`, `src/rule-view.tsx` | The agent's figure rule, and the text to try it on |
| `src/method.tsx` | How the agent works and how it is tested |
| `tests/figure-rule.json` | What the Python rule says of several hundred sentences; replayed here, and checked again by `tests/bench/test_demo.py` |

The runs are not public, so CI cannot tell whether `src/data` still matches them: `tools/export_demo.py --check` does, on the
author's machine.
