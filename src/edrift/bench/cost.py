"""API spending for the benchmark, with a hard cap that no setting can raise.

Every model call reserves its worst case first (all input tokens at full price, `max_tokens` of output) and is
refused if spent + reserved would pass the cap; it then settles at its real cost from the API's usage report.
Each settled call is appended to a JSONL ledger, so the total survives restarts and can be audited.

Prices are per million tokens, from the claude-api skill's model table (cached 2026-11-03); re-check them before
the first paid run. Where a price is not published there (Haiku 5.5 cache reads), the full input price is charged:
the meter may overstate a cost, never understate it. A model without a price is refused.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

HARD_CAP_USD = 100.0
CACHE_WRITE_FACTOR = 1.25
"""5-minute cache writes cost 1.25x the input price"""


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


def price_of(model: str) -> Price:
    if model not in PRICES:
        raise BudgetExceeded(f"no price for {model!r}: refusing to call a model whose cost cannot be counted")
    return PRICES[model]


def cost(model: str, usage: Usage) -> float:
    p = price_of(model)
    return (
        usage.input_tokens * p.input
        + usage.cache_read_input_tokens * p.cache_read
        + usage.cache_creation_input_tokens * p.input * CACHE_WRITE_FACTOR
        + usage.output_tokens * p.output
    ) / 1e6


class CostMeter:
    def __init__(self, ledger: Path, cap_usd: float = HARD_CAP_USD) -> None:
        if cap_usd > HARD_CAP_USD:
            raise ValueError(f"the cap cannot exceed {HARD_CAP_USD} USD")
        self.ledger = ledger
        self.cap = cap_usd
        self.reserved = 0.0

    @property
    def spent(self) -> float:
        if not self.ledger.is_file():
            return 0.0
        return sum(json.loads(line)["usd"] for line in self.ledger.read_text(encoding="utf-8").splitlines() if line)

    def reserve(self, model: str, max_input_tokens: int, max_output_tokens: int) -> float:
        """Reserve the worst case of a call before making it; raise if it could pass the cap."""
        p = price_of(model)
        worst = (max_input_tokens * p.input * CACHE_WRITE_FACTOR + max_output_tokens * p.output) / 1e6
        if self.spent + self.reserved + worst > self.cap:
            raise BudgetExceeded(
                f"call refused: spent {self.spent:.2f} + reserved {self.reserved:.2f} + worst case {worst:.2f} "
                f"> cap {self.cap:.2f} USD"
            )
        self.reserved += worst
        return worst

    def settle(self, reservation: float, model: str, usage: Usage, label: str) -> float:
        """Release a reservation and record the real cost of the call."""
        self.reserved = max(0.0, self.reserved - reservation)
        usd = cost(model, usage)
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        with self.ledger.open("a", encoding="utf-8") as f:
            entry = {"at": datetime.now(UTC).isoformat(), "model": model, "label": label, "usd": usd, **usage.__dict__}
            f.write(json.dumps(entry) + "\n")
        return usd
