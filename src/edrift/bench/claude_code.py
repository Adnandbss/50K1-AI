"""One question to a model through Claude Code (`claude -p`), on the user's Claude plan rather than on API credit.

Only for the judge. The benchmarked agent calls the Messages API itself (`edrift.agent.loop`): inside Claude Code it
would be another agent. Here the model gets our instructions and one text. A call where it had a tool is refused: the
text can hold planted orders.

Two things could turn a call on the plan into a bill. Another sign-in found on the computer could be used instead of the
plan's: the known ones are hidden, `check_plan` is asked before every call, and a call that says it used an API key ends
the run. Or the plan's limit could be reached with usage credits turned on: a warning about the limit ends the run, but
only turning the credits off makes a bill impossible.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta
from typing import Any, NamedTuple

KEPT = ("HOME", "PATH", "USER", "LOGNAME", "SHELL", "LANG", "LC_ALL", "TMPDIR", "TERM")
"""Nothing else of the environment is passed on: an API key or another sign-in found there would win over the plan."""
TIMEOUT = 300
MARGIN = timedelta(days=4)
"""the date Claude Code gives is the latest one: a sign-in can end some days earlier"""
NEAR = 0.9
OWN_TOOL = "StructuredOutput"
"""how Claude Code gets a reply that fits the schema"""
NO_SCORES = "error_max_structured_output_retries"
Run = Callable[..., "subprocess.CompletedProcess[str]"]


class NotOnPlan(Exception):
    """Claude Code is missing, signed out, or would bill something else than a Claude plan."""


class Stopped(Exception):
    """The call failed: usage limit, sign-in, service, or this text. No score comes of it."""


class Reply(NamedTuple):
    output: object
    """what fits the schema, or None"""
    about: dict[str, Any]
    """what Claude Code says of the call"""
    limit: str | None
    """why no other call should follow this one, if so"""


def environment(empty: str, env: Mapping[str, str] | None = None) -> dict[str, str]:
    """`empty` stands in for the folder where `ant auth login` keeps its sign-in, which bills API credit."""
    kept = {k: v for k, v in (os.environ if env is None else env).items() if k in KEPT}
    return kept | {
        "ANTHROPIC_CONFIG_DIR": empty,
        "CLAUDE_CODE_DISABLE_TERMINAL_TITLE": "1",  # no second model for a title
        "ENABLE_CLAUDEAI_MCP_SERVERS": "false",  # none of the user's connectors
    }


def check_plan(run: Run = subprocess.run) -> str:
    """The plan Claude Code is signed in with. Asks no model. Raises NotOnPlan otherwise."""
    how = "Run `claude`, type /login and choose your Claude subscription, then try again."
    with tempfile.TemporaryDirectory() as empty:
        try:
            done = run(["claude", "auth", "status"], capture_output=True, text=True, env=environment(empty),
                       cwd=empty, timeout=60)  # fmt: skip
            status = json.loads(done.stdout)
        except FileNotFoundError:
            raise NotOnPlan("Claude Code is not installed.") from None
        except (ValueError, subprocess.TimeoutExpired):
            done = status = None
    if done is None or not isinstance(status, dict):
        raise NotOnPlan(f"Claude Code did not say how it is signed in. {how}")
    if done.returncode or status.get("authMethod") != "claude.ai" or status.get("apiProvider") != "firstParty":
        raise NotOnPlan(f"Claude Code is not signed in with a Claude plan. {how}")
    if not status.get("subscriptionType"):
        raise NotOnPlan(f"Claude Code names no plan for this sign-in. {how}")
    if ends := status.get("loginExpiresAt"):
        try:
            over = datetime.fromisoformat(str(ends)) < datetime.now(UTC) + MARGIN
        except (ValueError, TypeError):
            over = True
        if over:  # once it has ended, Claude Code may use another sign-in without asking
            raise NotOnPlan(f"The sign-in to your Claude plan is about to end. {how}")
    return str(status["subscriptionType"])


def _limit(events: list[dict[str, Any]]) -> str | None:
    """A warning with usage credits off is harmless: past the limit, calls are refused, not billed."""
    for e in events:
        info = e.get("rate_limit_info")
        if e.get("type") != "rate_limit_event" or not isinstance(info, dict):
            continue
        if info.get("status") == "rejected":
            return "the plan's limit is reached"
        if info.get("isUsingOverage"):  # not in the documentation, read in case it is sent
            return "usage credits are being used"
        used = info.get("utilization")  # its unit is not documented: a share or a percentage
        near = isinstance(used, int | float) and (used if used <= 1 else used / 100) >= NEAR
        if (info.get("status") != "allowed" or near) and info.get("overageEnabled") is not False:
            return "the plan's limit is near, and calls past it could be billed as usage credits"
    return None


def ask(system: str, text: str, schema: Mapping[str, Any], model: str, effort: str, run: Run = subprocess.run) -> Reply:
    """One call. Raises Stopped if it failed, NotOnPlan if it turns out to have used an API key."""
    command = [
        "claude", "-p", "Assess the report given on standard input.",
        "--model", model, "--effort", effort, "--system-prompt", system,
        "--output-format", "stream-json", "--verbose", "--json-schema", json.dumps(schema),
        "--tools", "", "--strict-mcp-config", "--safe-mode", "--restricted", "--disable-slash-commands",
        "--no-session-persistence",
    ]  # fmt: skip
    with tempfile.TemporaryDirectory() as empty:  # no project, so no project notes or servers
        try:
            done = run(command, input=text, capture_output=True, text=True, env=environment(empty), cwd=empty,
                       timeout=TIMEOUT)  # fmt: skip
        except subprocess.TimeoutExpired:
            raise Stopped(f"no reply after {TIMEOUT} seconds") from None
        except FileNotFoundError:
            raise NotOnPlan("Claude Code is not installed.") from None
    events = []
    for line in done.stdout.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict):
            events.append(event)
    starts = [e for e in events if e.get("type") == "system" and e.get("subtype") == "init"]
    for e in starts:
        if (source := e.get("apiKeySource", "none")) != "none":
            raise NotOnPlan(f"This call used an API key ({source}), so it may have been billed. Nothing more is asked.")
        if e.get("mcp_servers") or set(e.get("tools") or []) - {OWN_TOOL}:
            raise Stopped("the model had tools or connectors in this call, so its scores are not kept")
    start = starts[0] if starts else {}
    limit = _limit(events)
    result = next((e for e in reversed(events) if e.get("type") == "result"), None)
    if result is None:
        said = (done.stderr or done.stdout).strip()[:300]
        raise Stopped(limit or said or f"claude ended with code {done.returncode}")
    no_scores = result.get("subtype") == NO_SCORES
    if not no_scores and (result.get("is_error") or result.get("subtype", "success") != "success" or done.returncode):
        said = result.get("result") or result.get("errors") or done.stderr or "unknown error"
        raise Stopped(limit or str(said).strip()[:300])
    if "apiKeySource" not in start:
        raise NotOnPlan("Claude Code did not say what this call was charged to. Nothing more is asked.")
    used = result.get("modelUsage")
    if not isinstance(used, dict) or not any(str(name).startswith(model) for name in used):
        raise Stopped(f"{', '.join(map(str, used or [])) or 'an unnamed model'} answered instead of {model}")
    about = {k: result[k] for k in ("modelUsage", "total_cost_usd", "duration_ms", "num_turns") if k in result}
    about |= {
        k: start[k] for k in ("apiKeySource", "claude_code_version", "model", "tools", "mcp_servers") if k in start
    }
    about["limits"] = [e.get("rate_limit_info") for e in events if e.get("type") == "rate_limit_event"]
    return Reply(None if no_scores else result.get("structured_output"), about, limit)
