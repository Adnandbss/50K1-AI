"""The owner's scoring sheet: one HTML file, opened from the disk, that sends nothing anywhere."""

from __future__ import annotations

import json
from collections.abc import Sequence
from html import escape

from edrift.agent.prompts import CAUSES
from edrift.bench.judge import GLOSSARY, GUIDE, KEYS, RUBRIC, Cause, Judged

STYLE = """
:root{color-scheme:light}*{box-sizing:border-box}
body{margin:0;background:#f6f7f8;color:#1f2328;
font:16px/1.55 -apple-system,"Segoe UI",Helvetica,Arial,sans-serif}
main{max-width:860px;margin:0 auto;padding:24px 20px 80px}
h1{font-size:24px;margin:8px 0}h2{font-size:19px;margin:0 0 8px}
h3{font-size:15px;margin:20px 0 4px}p{margin:6px 0}ul{margin:4px 0;padding-left:20px}
header{position:sticky;top:0;z-index:1;background:#fff;border-bottom:1px solid #d8dde3}
header div{max-width:860px;margin:0 auto;padding:10px 20px;display:flex;gap:16px;align-items:center}
header span{flex:1}
button{font:inherit;padding:6px 14px;border:1px solid #1f5a99;border-radius:6px;
background:#2a6fbb;color:#fff;cursor:pointer}
button:focus-visible,input:focus-visible,summary:focus-visible{outline:3px solid #9cc3ec;outline-offset:2px}
article{scroll-margin-top:70px;background:#fff;border:1px solid #d8dde3;border-radius:8px;padding:20px;margin:24px 0}
article.done{border-left:5px solid #2a6fbb}.why{margin:4px 0}.muted,details{color:#59636e;font-size:14px}
details ul{overflow-wrap:anywhere}
fieldset{border:0;border-top:1px solid #e4e7eb;margin:12px 0 0;padding:12px 0 0}
legend{font-weight:600;padding:0;float:left;width:100%}
legend span{display:block;font-weight:400}legend+label{clear:both}
label{display:flex;gap:8px;align-items:baseline;padding:3px 0;cursor:pointer}
pre{white-space:pre-wrap;font:inherit;margin:6px 0}
"""

SCRIPT = """
const S = JSON.parse(document.getElementById('sheet').textContent), KEY = 'edrift-' + S.fingerprint;
let scores = {};
try { scores = JSON.parse(localStorage.getItem(KEY)) || {}; } catch (e) {}
const whole = id => S.keys.every(k => scores[id] && k in scores[id]);
function show() {
  const n = S.reports.filter(whole).length;
  document.getElementById('count').textContent = n + ' of ' + S.reports.length + ' reports scored';
  S.reports.forEach((id, k) => document.getElementById('r' + k).classList.toggle('done', whole(id)));
}
document.querySelectorAll('input[type=radio]').forEach(i => {
  const id = S.reports[i.dataset.report], key = i.dataset.key;
  i.checked = !!scores[id] && scores[id][key] === Number(i.value);
  i.addEventListener('change', () => {
    (scores[id] = scores[id] || {})[key] = Number(i.value);
    let kept = true;
    try { localStorage.setItem(KEY, JSON.stringify(scores)); } catch (e) { kept = false; }
    show();
    if (!kept) document.getElementById('count').textContent += '. Not kept by this browser: save before closing';
  });
});
document.getElementById('save').addEventListener('click', () => {
  const missing = S.reports.findIndex(id => !whole(id));
  if (missing >= 0) {
    const article = document.getElementById('r' + missing), id = S.reports[missing];
    const key = S.keys.find(k => !scores[id] || !(k in scores[id]));
    article.querySelector(`input[data-key="${key}"]`).focus();
    document.getElementById('count').textContent = 'Report ' + (missing + 1) + ' is not fully scored yet';
    return;
  }
  const out = {fingerprint: S.fingerprint, reports: S.reports.map(id => ({case_id: id, scores: scores[id]}))};
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(out, null, 1)], {type: 'application/json'}));
  a.download = S.file; a.click();
});
show();
"""

PAGE = """\
<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Scoring sheet</title>
<style>{style}</style></head><body>
<header><div><span id="count" role="status"></span>
<button id="save" type="button">Save my scores</button></div></header>
<main><h1>How good is each explanation?</h1>
{guide}
<p>A model scores the same reports and gets the same explanations. Do not look a report up elsewhere before you have
finished.</p>
<p>Your choices are kept in this browser as you go. At the end, <em>Save my scores</em> writes a file,
<code>{file}</code>, to your downloads; nothing is sent.</p>
<details><summary>What each cause means</summary><pre>{causes}</pre></details>
<details><summary>What the cited names mean</summary><pre>{glossary}</pre></details>
{articles}</main>
<script type="application/json" id="sheet">{data}</script><script>{script}</script></body></html>
"""


def _bullets(items: Sequence[str]) -> str:
    return "<ul>" + "".join(f"<li>{escape(i)}</li>" for i in items) + "</ul>" if items else "<p>None.</p>"


def _cause(c: Cause) -> str:
    said = "" if c.confidence is None else f", stated confidence {c.confidence:.0%}"
    title = f"{c.cause.replace('_', ' ')}{said}{', ' + c.dates if c.dates else ''}"
    return (
        f"<p class='why'><strong>{escape(title)}.</strong> {escape(c.why)}</p>"
        f"<details open><summary>Values cited</summary>{_bullets(c.values)}</details>"
    )


def _questions(k: int) -> str:
    out = []
    for q in RUBRIC:
        choices = "".join(
            f"<label><input type='radio' name='r{k}-{q.key}' data-report='{k}' data-key='{q.key}' value='{s}'>"
            f"<span>{s}: {escape(level)}</span></label>"
            for s, level in enumerate(q.levels)
        )
        out.append(f"<fieldset><legend>{escape(q.title)}<span>{escape(q.ask)}</span></legend>{choices}</fieldset>")
    return "".join(out)


def scoring_sheet(judged: Sequence[Judged], fingerprint: str, file: str) -> str:
    """Every report with the rubric under it. Reports are numbered: a case number would let its answer be looked up."""
    articles = []
    for k, j in enumerate(judged):
        e = j.exhibit
        articles.append(
            f"<article id='r{k}'><h2>Report {k + 1}</h2><p>{escape(e.question)}</p>"
            f"<h3>Site documents</h3>{_bullets(e.documents)}<h3>Summary</h3><p>{escape(e.summary)}</p>"
            f"<h3>Causes, most likely first</h3>{''.join(_cause(c) for c in e.causes)}"
            f"<h3>Causes ruled out</h3>{''.join(_cause(c) for c in e.ruled_out) or '<p>None.</p>'}"
            f"<h3>Checks on site</h3>{_bullets(e.checks)}{_questions(k)}</article>"
        )
    data = {"fingerprint": fingerprint, "keys": KEYS, "reports": [j.case_id for j in judged], "file": file}
    return PAGE.format(
        style=STYLE, script=SCRIPT, file=escape(file), causes=escape(CAUSES), glossary=escape(GLOSSARY),
        guide="".join(f"<p>{escape(p)}</p>" for p in GUIDE.split("\n\n")), articles="".join(articles),
        data=json.dumps(data).replace("<", "\\u003c"),
    )  # fmt: skip
