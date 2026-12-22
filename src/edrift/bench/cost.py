"""API spending for the benchmark, with a hard cap that no setting can raise.

One ledger for the whole benchmark (`runs/cost_ledger.jsonl`, fixed): every run, every candidate and every process
writes to it, so the cap covers them all. Each model call first reserves its worst case (all input tokens priced as
one-hour cache writes, plus `max_tokens` of output) and is refused if settled + open reservations + this one would
pass the cap. It then settles at its real cost from the API's usage report, or releases the reservation if the call
failed. A call that cost more than it reserved is recorded as an overrun and stops the run.
Reservations are written to the ledger under a file lock, so parallel processes see each other's. A reservation
left open by a crashed process keeps counting: the meter may overstate spending, never understate it.

Prices are per million tokens, from Anthropic's price page (platform.claude.com, checked on 2026-12-21). For the
fallback models' cache reads the full input price is charged. A model without a price is refused.

Haiku 5.5 has two prices: a call whose prompt (cache included) passes 100,000 tokens pays five times more. A
reservation is always made at the higher one; a call settles at the one its prompt falls under. Until addendum 10
every Haiku call was settled at the higher price: those ledger lines are left as they are, and overstate spending.

Server-side fallbacks: when a model declines a request for policy reasons, the API can rerun it on another model in
the same call, billed at that model's prices. A call that may fall back reserves its worst case on every model, and
settles each attempt the API reports (`usage.iterations`) at its own model's prices. The API tries the fallbacks in
order, so the reservation covers a rerun on each of them.
"""

from __future__ import annotations

import fcntl
import json
import re
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import httpx2
from anthropic import Anthropic, AnthropicError

HARD_CAP_USD = 100.0
LEDGER = Path(__file__).resolve().parents[3] / "runs" / "cost_ledger.jsonl"
CACHE_WRITE_5M = 1.25
CACHE_WRITE_1H = 2.0
"""cache writes cost 1.25x the input price (5-minute lifetime) or 2x (one hour)"""


@dataclass(frozen=True)
class Price:
    input: float
    output: float
    cache_read: float


PRICES: dict[str, Price] = {
    "claude-opus-5-5": Price(input=4.00, output=20.00, cache_read=0.20),
    "claude-sonnet-5-5": Price(input=2.00, output=10.00, cache_read=0.10),
    "claude-haiku-5-5": Price(input=0.50, output=2.50, cache_read=0.05),  # prompts over 100,000 tokens; see SHORT
    # fallback targets only (Opus 5.5 falls back to Opus 5 or Opus 4.8, Sonnet 5.5 to Sonnet 5)
    "claude-opus-5": Price(input=5.00, output=25.00, cache_read=5.00),
    "claude-opus-4-8": Price(input=5.00, output=25.00, cache_read=5.00),
    "claude-sonnet-5": Price(input=2.00, output=10.00, cache_read=2.00),
}
SHORT_PROMPT = 100_000
SHORT: dict[str, Price] = {"claude-haiku-5-5": Price(input=0.10, output=0.50, cache_read=0.01)}
"""the price of a call whose prompt holds at most SHORT_PROMPT tokens, for the models that have one"""


class BudgetExceeded(RuntimeError):
    pass


@dataclass(frozen=True)
class Usage:
    input_tokens: int
    output_tokens: int
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0
    """5-minute cache writes"""
    cache_creation_1h_input_tokens: int = 0


@dataclass(frozen=True)
class Reservation:
    id: str
    model: str
    usd: float


def _alias(model: str) -> str:
    return re.sub(r"-\d{8}$", "", model)


def price_of(model: str) -> Price:
    """A model's price, the highest if it has two; a dated id (claude-opus-5-20260101) is priced as its alias."""
    name = _alias(model)
    if name not in PRICES:
        raise BudgetExceeded(f"no price for {model!r}: refusing to call a model whose cost cannot be counted")
    return PRICES[name]


def worst_case(model: str, max_input_tokens: int, max_output_tokens: int, fallbacks: Sequence[str] = ()) -> float:
    """The most a call can cost: all input as one-hour cache writes plus all the output allowed, on the requested
    model and, when it may fall back, once more on each fallback model (the API tries them in order)."""

    def on(name: str) -> float:
        p = price_of(name)
        return (max_input_tokens * p.input * CACHE_WRITE_1H + max_output_tokens * p.output) / 1e6

    return on(model) + sum(on(f) for f in fallbacks)


def cost(model: str, usage: Usage) -> float:
    p = price_of(model)
    prompt = (
        usage.input_tokens
        + usage.cache_read_input_tokens
        + usage.cache_creation_input_tokens
        + usage.cache_creation_1h_input_tokens
    )
    if prompt <= SHORT_PROMPT:
        p = SHORT.get(_alias(model), p)
    return (
        usage.input_tokens * p.input
        + usage.cache_read_input_tokens * p.cache_read
        + usage.cache_creation_input_tokens * p.input * CACHE_WRITE_5M
        + usage.cache_creation_1h_input_tokens * p.input * CACHE_WRITE_1H
        + usage.output_tokens * p.output
    ) / 1e6


class NotSignedIn(RuntimeError):
    pass


def check_signed_in(client: Anthropic) -> None:
    """Raise unless the client has a credential that works out to a token. To be called before the first reservation: a
    call that fails for want of one never leaves the computer, but the meter could not know and would book its worst
    case. No model is called; a stored sign-in may be renewed, as before any call."""
    if client.api_key or client.auth_token:
        return
    how = "sign in with `ant auth login`, or set ANTHROPIC_API_KEY where this program starts"
    if client.credentials is None:
        raise NotSignedIn(f"no Anthropic credential found: {how}")
    try:
        client.credentials()
    except (AnthropicError, OSError, ValueError, httpx2.HTTPError) as e:
        raise NotSignedIn(
            f"the stored Anthropic sign-in could not be used ({type(e).__name__}): check the connection, or {how}"
        ) from e


class CostMeter:
    """All methods read the ledger afresh: the file, not this object, holds the state."""

    def __init__(self) -> None:
        self.ledger = LEDGER  # module constant, so every meter shares one cap (tests point it elsewhere)
        self.cap = HARD_CAP_USD

    @contextmanager
    def _locked(self) -> Iterator[None]:
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        with self.ledger.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def _entries(self) -> list[dict[str, object]]:
        if not self.ledger.is_file():
            return []
        return [json.loads(line) for line in self.ledger.read_text(encoding="utf-8").splitlines() if line]

    def _append(self, entry: dict[str, object]) -> None:
        with self.ledger.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"at": datetime.now(UTC).isoformat(), **entry}) + "\n")

    def _totals(self) -> tuple[float, float]:
        entries = self._entries()
        closed = {e["id"] for e in entries if e["type"] in ("settle", "release")}
        spent = sum(float(e["usd"]) for e in entries if e["type"] == "settle")  # type: ignore[arg-type]
        reserved = sum(float(e["usd"]) for e in entries if e["type"] == "reserve" and e["id"] not in closed)  # type: ignore[arg-type]
        return spent, reserved

    @property
    def spent(self) -> float:
        return self._totals()[0]

    @property
    def reserved(self) -> float:
        return self._totals()[1]

    def reserve(
        self, model: str, max_input_tokens: int, max_output_tokens: int, label: str, fallbacks: Sequence[str] = ()
    ) -> Reservation:
        """Reserve the worst case of a call before making it; raise if it could pass the cap. With fallbacks, the
        API tries them in order until one accepts, so the worst case is the call on `model` plus one rerun on each."""
        worst = worst_case(model, max_input_tokens, max_output_tokens, fallbacks)
        with self._locked():
            spent, reserved = self._totals()
            if spent + reserved + worst > self.cap:
                raise BudgetExceeded(
                    f"call refused: spent {spent:.2f} + reserved {reserved:.2f} + worst case {worst:.2f} "
                    f"> cap {self.cap:.2f} USD"
                )
            reservation = Reservation(id=uuid.uuid4().hex, model=model, usd=worst)
            self._append({"type": "reserve", "id": reservation.id, "model": model, "label": label, "usd": worst})
        return reservation

    def settle(self, reservation: Reservation, usage: Usage, label: str) -> float:
        """Close a reservation with the real cost of the call. Raises after recording it if the call overran."""
        return self.settle_parts(reservation, [(reservation.model, usage)], label)

    def settle_parts(self, reservation: Reservation, parts: Sequence[tuple[str, Usage]], label: str) -> float:
        """Close a reservation with the real cost of each attempt of the call (several when it fell back), each at
        its own model's prices. Raises after recording it if the call overran."""
        usd = sum(cost(model, usage) for model, usage in parts)
        overrun = max(0.0, usd - reservation.usd)
        with self._locked():
            entry = {"type": "settle", "id": reservation.id, "model": reservation.model, "label": label, "usd": usd}
            totals = {k: sum(getattr(u, k) for _, u in parts) for k in Usage.__dataclass_fields__}
            models = [m for m, _ in parts]
            self._append({**entry, "overrun": overrun, **totals, **({"models": models} if len(parts) > 1 else {})})
        if overrun > 0:
            raise BudgetExceeded(f"{label}: cost {usd:.4f} USD exceeded its reservation by {overrun:.4f}; stop the run")
        return usd

    def settle_unknown(self, reservation: Reservation, reason: str) -> float:
        """Close a reservation whose call failed after it may have been billed: its worst case counts as spent, so
        the meter overstates rather than understates."""
        with self._locked():
            self._append(
                {"type": "settle", "id": reservation.id, "model": reservation.model, "label": reason,
                 "usd": reservation.usd, "overrun": 0.0, "unknown": True}
            )  # fmt: skip
        return reservation.usd

    def release(self, reservation: Reservation, reason: str) -> None:
        """Close a reservation whose call was not made or failed before any usage."""
        with self._locked():
            self._append({"type": "release", "id": reservation.id, "reason": reason, "usd": 0.0})
