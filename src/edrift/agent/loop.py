"""The agent loop, written by hand on the Messages API (Python SDK `anthropic`), so every decision is visible.

Each turn sends the whole conversation and appends the model's reply unchanged, so the prompt prefix only grows:
the system prompt and tools are fixed for the investigation, nothing earlier is ever edited. That keeps the prompt
cache warm (one breakpoint after the system prompt, shared by every case of a candidate, and automatic caching on
the growing tail) and keeps the model's earlier thinking valid (thinking blocks are bound to the exact history that
produced them; `prefix_mismatch_behavior: "error"` turns any accidental edit into an error rather than silently
degraded reasoning).

Settings, and why:
- adaptive thinking with an explicit effort: on Opus 5.5 thinking cannot be turned off and effort defaults to
  medium, so the effort is always stated; `display: "summarized"` keeps a readable summary of the reasoning in the
  trace, which the failure taxonomy needs;
- strict tools and `tool_choice` auto: forced tool choice is refused by Opus 5.5 and Sonnet 5.5, so the report is
  asked for in the prompt, and a turn that ends without one gets one reminder;
- server-side fallbacks (`fallbacks: "default"`) on Opus and Sonnet: if a safety classifier declines a turn, the
  API reruns it on another model inside the same call instead of failing the case;
- streaming, with the SDK assembling the final message: long thinking turns cannot hit an HTTP timeout. Eager
  input streaming is left off: tool inputs here are a few dates, and strict schema validation by the server matters
  more than seeing them early;
- at most `max_turns` calls; every call reserves its worst case with the `CostMeter` first and settles at its
  real cost after.

What ends an investigation: a report that passes the guardrail (one repair turn is allowed), a second failed report,
a refusal, an output cut by `max_tokens`, a second turn without a report, or the turn limit. All but the first
count as an abstention.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import anthropic
from anthropic import Anthropic

from edrift.agent import prompts
from edrift.agent.report import SUBMIT, Check, check
from edrift.agent.trace import Trace, dump
from edrift.analysis.workspace import ToolError
from edrift.bench.cost import CostMeter, Usage, price_of

Effort = Literal["low", "medium", "high", "xhigh", "max"]
FALLBACKS: dict[str, tuple[str, ...]] = {
    "claude-opus-5-5": ("claude-opus-5", "claude-opus-4-8"),
    "claude-sonnet-5-5": ("claude-sonnet-5",),
}
"""models whose refusals the API can rerun on another model, and the models it may use (for the cost reservation)"""
BETA_FALLBACK = "server-side-fallback-2026-07-01"
BETA_BINDING = "thinking-binding-controls-2026-08-01"
CHARS_PER_TOKEN = 3
"""for the input reservation: JSON-heavy prompts run near 3-4 characters per token; 3 overstates the count"""
NOT_BILLED = (
    anthropic.BadRequestError,
    anthropic.AuthenticationError,
    anthropic.PermissionDeniedError,
    anthropic.NotFoundError,
    anthropic.UnprocessableEntityError,
    anthropic.RateLimitError,
)
DROPPED_BEFORE_FALLBACK = {"thinking", "redacted_thinking", "tool_use", "server_tool_use"}

Executor = Callable[[str, Mapping[str, object]], dict[str, Any]]


@dataclass(frozen=True)
class AgentConfig:
    model: str = "claude-opus-5-5"
    effort: Effort = "medium"
    max_tokens: int = 32000
    max_turns: int = 12


@dataclass
class Outcome:
    check: Check | None
    reason: Literal["report", "guardrail", "no_report", "turn_limit", "refusal", "max_tokens", "truncated"]
    usd: float = 0.0
    turns: int = 0
    tool_calls: int = 0
    seconds: float = 0.0
    models: list[str] = field(default_factory=list)
    """the model that produced each response (a fallback shows here)"""


def attempts(message: Any, requested: str, fallbacks: Sequence[str] = ()) -> list[tuple[str, Usage]]:
    """Each billed attempt of a call with its model: several when the API fell back to another model. An attempt
    that does not name its model is priced at the requested model when it is the only one, and at the dearest model
    the call could have run on otherwise, so the cost is never understated."""
    usage = message.usage
    rows = [i for i in (getattr(usage, "iterations", None) or []) if hasattr(i, "input_tokens")] or [usage]
    dearest = max((requested, *fallbacks), key=lambda m: price_of(m).output)
    out = []
    for row in rows:
        created = getattr(row, "cache_creation", None)
        five = created.ephemeral_5m_input_tokens if created else (row.cache_creation_input_tokens or 0)
        hour = created.ephemeral_1h_input_tokens if created else 0
        out.append(
            (
                getattr(row, "model", None) or (requested if len(rows) == 1 else dearest),
                Usage(
                    input_tokens=row.input_tokens or 0,
                    output_tokens=row.output_tokens or 0,
                    cache_read_input_tokens=row.cache_read_input_tokens or 0,
                    cache_creation_input_tokens=five,
                    cache_creation_1h_input_tokens=hour,
                ),
            )
        )
    return out


def _last_fallback(content: Sequence[Any]) -> int | None:
    return max((k for k, b in enumerate(content) if b.type == "fallback"), default=None)


def echo(content: Sequence[Any]) -> list[Any]:
    """The reply as it goes back into the history. After a fallback mid-output, the declined model's thinking and
    tool calls before the last `fallback` block are left out (the API requires it); the block itself stays."""
    last = _last_fallback(content)
    if last is None:
        return list(content)
    return [b for k, b in enumerate(content) if k >= last or b.type not in DROPPED_BEFORE_FALLBACK]


def live(content: Sequence[Any]) -> list[Any]:
    """The blocks of the model that served the reply: the tool calls to run are these."""
    last = _last_fallback(content)
    return list(content) if last is None else list(content[last + 1 :])


class Session:
    """One investigation's conversation, results and cost."""

    def __init__(
        self,
        client: Anthropic,
        cfg: AgentConfig,
        system: str,
        tools: Sequence[Mapping[str, Any]],
        meter: CostMeter,
        trace: Trace,
        label: str,
    ) -> None:
        self.client, self.cfg, self.meter, self.trace, self.label = client, cfg, meter, trace, label
        self.system = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
        self.tools = list(tools)
        self.fallbacks = FALLBACKS.get(cfg.model, ())
        self.messages: list[dict[str, Any]] = []
        self.usd = 0.0
        self.models: list[str] = []
        trace.write("start", label=label, config=cfg.__dict__, system=system, tools=self.tools)

    def add_user(self, content: str | list[dict[str, Any]]) -> None:
        self.messages.append({"role": "user", "content": content})
        self.trace.write("user", content=content)

    def params(self) -> dict[str, Any]:
        params: dict[str, Any] = {
            "model": self.cfg.model,
            "max_tokens": self.cfg.max_tokens,
            "system": self.system,
            "tools": self.tools,
            "messages": self.messages,
            "thinking": {
                "type": "adaptive",
                "display": "summarized",
                "block_binding": {"prefix_mismatch_behavior": "error"},
            },
            "output_config": {"effort": self.cfg.effort},
            "cache_control": {"type": "ephemeral"},
            "betas": [BETA_BINDING, *([BETA_FALLBACK] if self.fallbacks else [])],
        }
        if self.fallbacks:
            params["fallbacks"] = "default"
        return params

    def input_estimate(self) -> int:
        """The input tokens the next call is reserved for: the request's characters over CHARS_PER_TOKEN."""
        sent = {k: v for k, v in self.params().items() if k != "betas"}
        return len(json.dumps(dump(sent), default=str)) // CHARS_PER_TOKEN

    def call(self, turn: int) -> Any:
        params = self.params()
        reservation = self.meter.reserve(
            self.cfg.model, self.input_estimate(), self.cfg.max_tokens, f"{self.label} turn {turn}", self.fallbacks
        )
        started = time.monotonic()
        received = False
        try:
            with self.client.beta.messages.stream(**params) as stream:
                for _ in stream:
                    received = True
                message = stream.get_final_message()
            parts = attempts(message, self.cfg.model, self.fallbacks)
        except NOT_BILLED as e:
            self.meter.release(reservation, f"{type(e).__name__}")
            raise
        except anthropic.APIStatusError as e:
            # an error status before any output (an overload, a server error, after the SDK's retries) bills
            # nothing; one in the middle of a stream may have, so its worst case counts
            if received:
                self.meter.settle_unknown(reservation, f"{self.label} turn {turn}: {type(e).__name__} mid-stream")
            else:
                self.meter.release(reservation, f"{type(e).__name__} {e.status_code} before any output")
            raise
        except BaseException as e:
            self.meter.settle_unknown(reservation, f"{self.label} turn {turn}: {type(e).__name__}")
            raise
        seconds = time.monotonic() - started
        if message.stop_reason is None:
            # the stream ended before the message did: its usage is partial, so its worst case counts
            usd = self.meter.settle_unknown(reservation, f"{self.label} turn {turn}: stream ended early")
        else:
            usd = self.meter.settle_parts(reservation, parts, f"{self.label} turn {turn}")
        self.usd += usd
        self.models.append(str(message.model))
        self.trace.write(
            "response", turn=turn, model=message.model, stop_reason=message.stop_reason,
            stop_details=message.stop_details, content=message.content, usage=message.usage,
            input_transformations=getattr(message, "input_transformations", None), usd=usd, seconds=seconds,
        )  # fmt: skip
        return message


def investigate(
    client: Anthropic,
    cfg: AgentConfig,
    *,
    system: str,
    tools: Sequence[Mapping[str, Any]],
    request: str,
    question: str | None = None,
    execute: Executor | None,
    results: dict[str, object],
    tz: str,
    meter: CostMeter,
    trace: Trace,
    label: str,
) -> Outcome:
    """Run one investigation to its end. `results` holds the material already given (C0, C3) and receives every
    tool result under its ref; `execute` runs an analysis tool (None: the only tool is submit_report). `question` is
    the energy manager's question, whose figures (the site's id) a report may repeat; it defaults to `request`, the
    first message, which for C0 and C3 also carries the material."""
    session = Session(client, cfg, system, tools, meter, trace, label)
    session.add_user(request)
    started = time.monotonic()
    nudged = repaired = False
    tool_calls = 0
    last_check: Check | None = None

    def done(reason: Any, turns: int) -> Outcome:
        outcome = Outcome(
            check=last_check, reason=reason, usd=session.usd, turns=turns, tool_calls=tool_calls,
            seconds=time.monotonic() - started, models=session.models,
        )  # fmt: skip
        trace.write("end", reason=reason, usd=outcome.usd, turns=turns, tool_calls=tool_calls,
                    seconds=outcome.seconds, problems=last_check.problems if last_check else None)  # fmt: skip
        return outcome

    for turn in range(1, cfg.max_turns + 1):
        message = session.call(turn)
        session.messages.append({"role": "assistant", "content": echo(message.content)})
        if message.stop_reason is None:
            return done("truncated", turn)
        if message.stop_reason == "refusal":
            return done("refusal", turn)
        if message.stop_reason == "max_tokens":
            return done("max_tokens", turn)
        calls = [b for b in live(message.content) if b.type == "tool_use"]
        if not calls:
            if nudged:
                return done("no_report", turn)
            nudged = True
            last = turn + 1 == cfg.max_turns
            session.add_user(f"{prompts.NUDGE} {prompts.LAST_TURN}" if last else prompts.NUDGE)
            continue
        replies: list[dict[str, Any]] = []
        for block in calls:
            if block.name == SUBMIT:
                if len(calls) > 1:
                    replies.append({"type": "tool_result", "tool_use_id": block.id, "is_error": True,
                                    "content": prompts.ALONE})  # fmt: skip
                    continue
                last_check = check(block.input, results, tz, request if question is None else question)
                trace.write("guardrail", turn=turn, ok=last_check.ok, problems=last_check.problems,
                            cited=last_check.cited, traced=last_check.traced)  # fmt: skip
                if last_check.ok:
                    return done("report", turn)
                if repaired:
                    return done("guardrail", turn)
                repaired = True
                fix = "The report was not accepted:\n- " + "\n- ".join(last_check.problems)
                replies.append({"type": "tool_result", "tool_use_id": block.id, "is_error": True, "content": fix})
                continue
            ref = f"r{len([k for k in results if k.startswith('r')]) + 1}"
            tool_calls += 1
            replies.append(run_tool(execute, block, ref, results, trace, turn))
        if turn + 1 == cfg.max_turns:
            replies.append({"type": "text", "text": prompts.LAST_TURN})
        session.add_user(replies)
    return done("turn_limit", cfg.max_turns)


def run_tool(
    execute: Executor | None, block: Any, ref: str, results: dict[str, object], trace: Trace, turn: int
) -> dict[str, Any]:
    """Run one analysis tool call; its result (or error) is stored under `ref` and returned as a tool_result."""
    started = time.monotonic()
    error: str | None = None
    payload: dict[str, Any] | None = None
    try:
        if execute is None:
            raise ToolError(f"no tool named {block.name!r}: only submit_report is available")
        payload = execute(block.name, block.input)
    except ToolError as e:
        error = str(e)
    except Exception as e:  # a bug in a tool: the model is told, and the trace keeps it
        error = f"internal error in the tool ({type(e).__name__}): {e}"
        trace.write("tool_crash", turn=turn, ref=ref, name=block.name, error=repr(e))
    results[ref] = payload if error is None else {"error": error}
    trace.write("tool", turn=turn, ref=ref, name=block.name, input=block.input, ok=error is None,
                result=results[ref], seconds=time.monotonic() - started)  # fmt: skip
    body = {"ref": ref, "result": payload} if error is None else {"ref": ref, "error": error}
    reply: dict[str, Any] = {
        "type": "tool_result",
        "tool_use_id": block.id,
        "content": json.dumps(body, ensure_ascii=False, separators=(",", ":")),
    }
    if error is not None:
        reply["is_error"] = True
    return reply
