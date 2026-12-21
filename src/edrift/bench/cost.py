"""API spending for the benchmark, with a hard cap that no setting can raise.

One ledger for the whole benchmark (`runs/cost_ledger.jsonl`, fixed): every run, every candidate and every process
writes to it, so the cap covers them all. Each model call first reserves its worst case (all input tokens priced as
one-hour cache writes, plus `max_tokens` of output) and is refused if settled + open reservations + this one would
pass the cap. It then settles at its real cost from the API's usage report, or releases the reservation if the call
failed. A call that cost more than it reserved is recorded as an overrun and stops the run.
Reservations are written to the ledger under a file lock, so parallel processes see each other's. A reservation
left open by a crashed process keeps counting: the meter may overstate spending, never understate it.

Prices are per million tokens, from Anthropic's model price table as listed in the claude-api reference (cached
2026-11-03); re-check them before the first paid run. Where a price is not listed (Haiku 5.5 cache reads), the full
input price is charged. A model without a price is refused.
"""

from __future__ import annotations

import fcntl
import json
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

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
    # Haiku 5.5: $0.10 / $0.50 up to 100K prompt tokens, $0.50 / $2.50 beyond; the higher tier is charged always
    "claude-haiku-5-5": Price(input=0.50, output=2.50, cache_read=0.50),
}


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


def price_of(model: str) -> Price:
    if model not in PRICES:
        raise BudgetExceeded(f"no price for {model!r}: refusing to call a model whose cost cannot be counted")
    return PRICES[model]


def cost(model: str, usage: Usage) -> float:
    p = price_of(model)
    return (
        usage.input_tokens * p.input
        + usage.cache_read_input_tokens * p.cache_read
        + usage.cache_creation_input_tokens * p.input * CACHE_WRITE_5M
        + usage.cache_creation_1h_input_tokens * p.input * CACHE_WRITE_1H
        + usage.output_tokens * p.output
    ) / 1e6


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

    def reserve(self, model: str, max_input_tokens: int, max_output_tokens: int, label: str) -> Reservation:
        """Reserve the worst case of a call before making it; raise if it could pass the cap."""
        p = price_of(model)
        worst = (max_input_tokens * p.input * CACHE_WRITE_1H + max_output_tokens * p.output) / 1e6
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
        usd = cost(reservation.model, usage)
        overrun = max(0.0, usd - reservation.usd)
        with self._locked():
            entry = {"type": "settle", "id": reservation.id, "model": reservation.model, "label": label, "usd": usd}
            self._append({**entry, "overrun": overrun, **usage.__dict__})
        if overrun > 0:
            raise BudgetExceeded(f"{label}: cost {usd:.4f} USD exceeded its reservation by {overrun:.4f}; stop the run")
        return usd

    def release(self, reservation: Reservation, reason: str) -> None:
        """Close a reservation whose call was not made or failed before any usage."""
        with self._locked():
            self._append({"type": "release", "id": reservation.id, "reason": reason, "usd": 0.0})
