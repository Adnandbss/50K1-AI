"""What a run on the test split must respect (criteria, addendum 10): its name, its settings, and its failures.

The names are the ones tools/score_runs.py reads, so a run made with the wrong model cannot be scored as another."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Collection, Iterable

FINAL: dict[str, tuple[str, str]] = {
    "c5_opus": ("c5", "claude-opus-5-5"),
    "c5_sonnet": ("c5", "claude-sonnet-5-5"),
    "c5_haiku": ("c5", "claude-haiku-5-5"),
    "c4_opus": ("c4", "claude-opus-5-5"),
    "c3_opus": ("c3", "claude-opus-5-5"),
    "c0_opus": ("c0", "claude-opus-5-5"),
}
"""scored name -> the runner's candidate and model"""
EFFORT, MAX_TOKENS, MAX_TURNS = "medium", 32000, 12
ATTEMPTS = 3
"""a case that failed this many times for a technical reason may be given up, as an abstention"""
_NAME = re.compile(r"test_(c\d_[a-z]+)(_r[23])?(_\d+)?")


def refusal(
    run: str, kind: str, model: str, *, effort: str, max_tokens: int, max_turns: int, overwrite: bool
) -> str | None:
    """Why a run on the test split may not start; None if it may."""
    if overwrite:
        return "answers on the test split are never discarded: use --resume"
    match = _NAME.fullmatch(run)
    if match is None or match[1] not in FINAL:
        return f"name it test_<{'|'.join(FINAL)}>, then _r2 or _r3 for a repeat, then _<number> for a part (--run)"
    if match[2] and not match[1].startswith("c5_"):
        return "only C5 is repeated"
    if FINAL[match[1]] != (kind, model):
        return f"{run} must be {' on '.join(FINAL[match[1]])}, not {kind} on {model}"
    if (effort, max_tokens, max_turns) != (EFFORT, MAX_TOKENS, MAX_TURNS):
        return f"the frozen settings are {EFFORT} effort, {MAX_TOKENS} output tokens and {MAX_TURNS} turns"
    return None


def given_up(failures: Iterable[str], answered: Collection[str]) -> list[str]:
    """The cases that failed three times and have no answer."""
    return [c for c, n in Counter(failures).items() if n >= ATTEMPTS and c not in answered]
