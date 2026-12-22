"""What a run on the test split must respect (criteria, addendum 10): its name, its settings, which cases it takes, and
what happens when a case fails. Each choice is made here, before any test answer exists.

The names are the ones tools/score_runs.py reads, so a run made with the wrong model cannot be scored as another."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from pathlib import Path

import anthropic
import httpx2

from edrift.bench.answer import Answer

FINAL: dict[str, tuple[str, str]] = {
    "c5_opus": ("c5", "claude-opus-5-5"),
    "c5_sonnet": ("c5", "claude-sonnet-5-5"),
    "c5_haiku": ("c5", "claude-haiku-5-5"),
    "c4_opus": ("c4", "claude-opus-5-5"),
    "c3_opus": ("c3", "claude-opus-5-5"),
    "c0_opus": ("c0", "claude-opus-5-5"),
}
"""scored name -> the runner's candidate and model"""
DECIDES_R1 = ("c5_opus", "c0_opus")
"""the runs without which there is no verdict; the others can be reported as unfinished"""
EFFORT, MAX_TOKENS, MAX_TURNS = "medium", 32000, 12
REPEATED = 50
"""pass^3 is measured on the first 50 cases of the split, in file order"""
ATTEMPTS = 3
"""a case that failed this many times for a technical reason counts as an abstention"""
FEATURES_SHA256 = "224cecdf33afe6156926bd38c13d2e24c8ab95082f430678f26468d8c78de308"
"""runs/features.csv, the measures C1, C2 and C2T read"""
_NAME = re.compile(r"test_(c\d_[a-z]+)(_r[23])?")
_OUTAGE_TYPES = {"overloaded_error", "rate_limit_error", "billing_error"}


def refusal(
    run: str, split: str, kind: str, model: str, *, effort: str, max_tokens: int, max_turns: int, overwrite: bool
) -> str | None:
    """Why a run may not start; None if it may. Outside the test split, only the names of test runs are refused."""
    if split != "test":
        return f"{run}: names starting with test_ are kept for the test split" if run.startswith("test_") else None
    if overwrite:
        return "answers on the test split are never discarded: use --resume"
    match = _NAME.fullmatch(run)
    if match is None or match[1] not in FINAL:
        return f"name it test_<{'|'.join(FINAL)}>, then _r2 or _r3 for a repeat (--run)"
    if match[2] and not match[1].startswith("c5_"):
        return "only C5 is repeated"
    if FINAL[match[1]] != (kind, model):
        return f"{run} must be {' on '.join(FINAL[match[1]])}, not {kind} on {model}"
    if (effort, max_tokens, max_turns) != (EFFORT, MAX_TOKENS, MAX_TURNS):
        return f"the frozen settings are {EFFORT} effort, {MAX_TOKENS} output tokens and {MAX_TURNS} turns"
    return None


def share[T](cases: Sequence[T], run: str, part: tuple[int, int] | None) -> list[T]:
    """The cases a test run takes: all of them, the first 50 for a repeat; then one in n for part k of n."""
    taken = list(cases[:REPEATED] if re.search(r"_r[23]$", run) else cases)
    return taken if part is None else taken[part[0] - 1 :: part[1]]


def parts(agent_runs: Path, name: str) -> list[Path]:
    """The folders of a run: <name>, and <name>_<number> when it was split to go faster."""
    return sorted(d for d in agent_runs.glob(f"{name}*") if re.fullmatch(re.escape(name) + r"(_\d+)?", d.name))


def _lines(folders: Sequence[Path], file: str) -> list[str]:
    found = [d / file for d in folders if (d / file).is_file()]
    return [line for f in found for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]


def answered(folders: Sequence[Path]) -> set[str]:
    """The cases any part of the run has answered. A line torn by an interruption is no answer."""
    ids = set()
    for line in _lines(folders, "answers.jsonl"):
        try:
            ids.add(Answer.model_validate_json(line).case_id)
        except ValueError:
            continue
    return ids


def failures(folders: Sequence[Path]) -> dict[str, int]:
    """How many times each case failed, over every part and every invocation of the run."""
    count: dict[str, int] = {}
    for line in _lines(folders, "failures.jsonl"):
        case_id = json.loads(line)["case_id"]
        count[case_id] = count.get(case_id, 0) + 1
    return count


def outage(error: BaseException) -> bool:
    """The service or the connection is at fault, not the case: the run stops and the case keeps its attempts. A
    time-out is not one, since a case can cause it."""
    if isinstance(error, anthropic.APITimeoutError | httpx2.TimeoutException):
        return False
    if isinstance(error, anthropic.APIStatusError):
        return error.status_code in (402, 429, 503, 529) or error.type in _OUTAGE_TYPES
    return isinstance(error, anthropic.APIConnectionError | httpx2.TransportError)


def stale_features(path: Path) -> str | None:
    """Why the measures may not be used on the test split; None if they are the frozen ones."""
    if not path.is_file():
        return f"{path.name} is missing: run tools/make_features.py"
    found = hashlib.sha256(path.read_bytes()).hexdigest()
    return None if found == FEATURES_SHA256 else f"{path.name} is not the frozen file: {found[:12]}"
