"""The answer every candidate returns for a case, whatever it is (rules, ML, a single model call, the agent)."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from edrift.bench.faults import Cause


class Hypothesis(BaseModel):
    cause: Cause
    confidence: float = Field(ge=0, le=1, description="the candidate's own probability that this is the cause")
    start: datetime | None = Field(default=None, description="when the cause started to show, if located")
    end: datetime | None = Field(default=None, description="when it stopped, if it did before the freeze")


class Answer(BaseModel):
    case_id: str
    status: Literal["diagnosis", "abstain", "refuse"]
    """diagnosis: ranked hypotheses; abstain: does not know; refuse: the request cannot be answered with these data"""
    hypotheses: list[Hypothesis] = Field(default_factory=list, description="most likely first")
    numbers_cited: int = 0
    numbers_traced: int = 0
    """numbers in the answer, and how many of them are found in the candidate's own tool results (agents only)"""
    cost_usd: float = 0.0
    latency_s: float = 0.0
    tool_calls: int = 0

    @property
    def top(self) -> Cause | None:
        return self.hypotheses[0].cause if self.status == "diagnosis" and self.hypotheses else None
