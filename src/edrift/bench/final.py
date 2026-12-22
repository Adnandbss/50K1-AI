"""What a run on the test split must respect (criteria, addendum 10): its name, its settings, which cases it takes, and
what happens when a case fails. Each choice is made here, before any test answer exists.

The names are the ones tools/score_runs.py reads, so a run made with the wrong model cannot be scored as another."""

from __future__ import annotations

import fcntl
import hashlib
import json
import re
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import NamedTuple

import anthropic
import httpx2

from edrift.bench.answer import Answer
from edrift.bench.cost import BudgetExceeded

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
"""a case with this many counted failures counts as an abstention"""
WAIT = timedelta(minutes=30)
"""a case that failed is tried again at the earliest this long after its last failure"""
FEATURES_SHA256 = "224cecdf33afe6156926bd38c13d2e24c8ab95082f430678f26468d8c78de308"
"""runs/features.csv, the measures C1, C2 and C2T read"""
_NAME = re.compile(r"test_(c\d_[a-z]+)(_r[23])?")
_RUN_NAME = re.compile(r"[A-Za-z0-9][\w.-]*")
_STOP_TYPES = {"overloaded_error", "rate_limit_error", "billing_error", "authentication_error", "permission_error"}


def refusal(
    run: str, split: str, kind: str, model: str, *, effort: str, max_tokens: int, max_turns: int, overwrite: bool
) -> str | None:
    """Why a run may not start; None if it may. Outside the test split, only what could reach a test run's folder is
    refused: a path, or a name starting with test_ (in any case, as macOS folders ignore it)."""
    if _RUN_NAME.fullmatch(run) is None:
        return f"{run!r} is not a run name: letters, digits, _, - and . only"
    if split != "test":
        reserved = run.casefold().startswith("test_")
        return f"{run}: names starting with test_ are kept for the test split" if reserved else None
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


def read_answers(files: Sequence[Path]) -> list[Answer]:
    """Every whole answer. A line torn by an interruption is no answer: its case is run again."""
    found = []
    for file in files:
        for line in file.read_text(encoding="utf-8").splitlines() if file.is_file() else []:
            try:
                found.append(Answer.model_validate_json(line))
            except ValueError:
                continue
    return found


def answered(folders: Sequence[Path]) -> set[str]:
    """The cases any part of the run has answered."""
    return {a.case_id for a in read_answers([d / "answers.jsonl" for d in folders])}


class Failure(NamedTuple):
    case_id: str
    at: datetime
    counted: bool


def failures(folders: Sequence[Path]) -> list[Failure]:
    """Every failure recorded by any part of the run, in any invocation."""
    found = []
    for file in (d / "failures.jsonl" for d in folders):
        for line in file.read_text(encoding="utf-8").splitlines() if file.is_file() else []:
            try:
                row = json.loads(line)
                found.append(Failure(row["case_id"], datetime.fromisoformat(row["at"]), bool(row["counted"])))
            except (ValueError, KeyError, TypeError):  # torn by an interruption
                continue
    return found


def counted(folders: Sequence[Path], case_id: str) -> int:
    return sum(f.counted for f in failures(folders) if f.case_id == case_id)


def append_line(file: Path, line: str) -> None:
    """One more line, on a line of its own even if the last one was torn."""
    whole = not file.is_file() or not (held := file.read_bytes()) or held.endswith(b"\n")
    with file.open("a", encoding="utf-8") as f:
        f.write(("" if whole else "\n") + line + "\n")


def not_the_case(error: BaseException) -> bool:
    """The account, the settings or the service is surely at fault, not the case. Other errors (a refused request, a
    server error, a time-out, a bug) can be either: `carry_out` tells them apart by what happens to the next case."""
    if isinstance(error, anthropic.APITimeoutError | httpx2.TimeoutException):
        return False
    if isinstance(error, anthropic.APIStatusError):
        return (
            error.status_code in (401, 402, 403, 404, 429, 503, 529)
            or error.type in _STOP_TYPES
            or "credit balance" in str(error).lower()  # seen as an invalid_request_error in the middle of a stream
        )
    return isinstance(
        error, BudgetExceeded | anthropic.APIConnectionError | anthropic.CredentialsError | httpx2.TransportError
    )


class FinalRun:
    """The answers and the failures of one run on the test split, shared by all its parts."""

    def __init__(self, agent_runs: Path, run: str, part: tuple[int, int] | None, say: Callable[[str], None]) -> None:
        self.agent_runs, self.run, self.say = agent_runs, run, say
        self.folder = agent_runs / (f"{run}_{part[0]}" if part else run)
        self.folder.mkdir(parents=True, exist_ok=True)

    def folders(self) -> list[Path]:
        return parts(self.agent_runs, self.run)

    @contextmanager
    def _locked(self) -> Iterator[None]:
        with (self.agent_runs / f".{self.run}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def record(self, answer: Answer) -> bool:
        """Keep the answer, unless another part has already answered the case: the first answer stands."""
        with self._locked():
            if answer.case_id in answered(self.folders()):
                self.say(f"{answer.case_id}: another part answered it meanwhile; the first answer stands")
                return False
            append_line(self.folder / "answers.jsonl", answer.model_dump_json())
            return True

    def fail(self, case_id: str, error: str, *, counts: bool, now: datetime) -> None:
        """Write the failure down; the third that counts makes the case an abstention."""
        row = {"case_id": case_id, "at": now.isoformat(), "counted": counts, "error": error}
        with self._locked():
            append_line(self.folder / "failures.jsonl", json.dumps(row))
        if counted(self.folders(), case_id) >= ATTEMPTS and self.record(Answer(case_id=case_id, status="abstain")):
            self.say(f"{case_id}: {ATTEMPTS} counted failures, it counts as an abstention")

    def carry_out(
        self,
        case_ids: Sequence[str],
        attempt: Callable[[str], Answer],
        over_budget: Callable[[], bool],
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> bool:
        """Answer the cases that have no answer; True when none is left without one.

        - Cases that never failed go first. A failure among them counts only once a later one is answered, which shows
          that the service works. Two failures in a row stop the run, and neither counts: the fault may be general.
        - Cases that already failed go last, half an hour after their last failure at the earliest; there, each failure
          counts.
        - An error that is surely not the case's stops the run and never counts."""
        last: dict[str, datetime] = {}
        for f in failures(self.folders()):
            last[f.case_id] = max(f.at, last.get(f.case_id, f.at))
        doubt: tuple[str, str] | None = None
        """a first failure that no later answer has yet pinned on its case"""

        def settle(counts: bool) -> None:
            nonlocal doubt
            if doubt is not None:
                self.fail(*doubt, counts=counts, now=clock())
                doubt = None

        for case_id in [c for c in case_ids if c not in last] + [c for c in case_ids if c in last]:
            if case_id in answered(self.folders()):
                continue
            if case_id in last:
                settle(counts=False)
                if clock() < last[case_id] + WAIT:
                    self.say(f"{case_id}: failed recently, to be tried again after {last[case_id] + WAIT:%H:%M} UTC")
                    continue
            if over_budget():
                self.say("stopping: this run's budget is spent")
                break
            try:
                answer = attempt(case_id)
            except Exception as e:
                said = f"{type(e).__name__}: {e}"
                if not_the_case(e):
                    self.say(f"stopping at {case_id}, which keeps its attempts: {said}")
                    break
                self.say(f"{case_id} failed: {said}")
                if case_id in last:
                    self.fail(case_id, said, counts=True, now=clock())
                elif doubt is None:
                    doubt = (case_id, said)
                else:
                    settle(counts=False)
                    self.fail(case_id, said, counts=False, now=clock())
                    self.say("stopping: two cases in a row failed, so the fault may be general; neither failure counts")
                    break
                continue
            settle(counts=True)
            self.record(answer)
        settle(counts=False)
        left = [c for c in case_ids if c not in answered(self.folders())]
        self.say(f"{len(case_ids) - len(left)} of {len(case_ids)} cases answered")
        return not left


def stale_features(path: Path) -> str | None:
    """Why the measures may not be used on the test split; None if they are the frozen ones."""
    if not path.is_file():
        return f"{path.name} is missing: run tools/make_features.py"
    found = hashlib.sha256(path.read_bytes()).hexdigest()
    return None if found == FEATURES_SHA256 else f"{path.name} is not the frozen file: {found[:12]}"
