"""One question to a model through Claude Code (`claude -p`), on the user's Claude plan and never on API credit.

Only for the judge. The benchmarked agent calls the Messages API itself (`edrift.agent.loop`): inside Claude Code it
would be another agent. Here the model gets our instructions and one text, has no tool, and sees none of the user's
settings, notes or extensions.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from collections.abc import Callable, Mapping
from typing import Any

KEPT = ("HOME", "PATH", "USER", "LOGNAME", "SHELL", "LANG", "LC_ALL", "TMPDIR", "TERM")
"""Nothing else of the environment is passed on: an API key or another sign-in found there would win over the plan."""
TIMEOUT = 300
Run = Callable[..., "subprocess.CompletedProcess[str]"]


class NotOnPlan(Exception):
    """Claude Code is missing, signed out, or would bill something else than a Claude plan."""


class Stopped(Exception):
    """The call failed for a reason that is not the report's: usage limit, sign-in, service. Nothing is recorded."""


def environment(env: Mapping[str, str] | None = None) -> dict[str, str]:
    return {k: v for k, v in (os.environ if env is None else env).items() if k in KEPT}


def check_plan(run: Run = subprocess.run) -> str:
    """The plan Claude Code is signed in with. Asks no model. Raises NotOnPlan otherwise."""
    how = "Run `claude`, type /login and choose your Claude subscription, then try again."
    try:
        done = run(["claude", "auth", "status"], capture_output=True, text=True, env=environment(), timeout=60)
        status = json.loads(done.stdout)
    except FileNotFoundError:
        raise NotOnPlan("Claude Code is not installed.") from None
    except (ValueError, subprocess.TimeoutExpired):
        raise NotOnPlan(f"Claude Code did not say how it is signed in. {how}") from None
    plan = status.get("subscriptionType")
    if done.returncode or status.get("authMethod") != "claude.ai" or status.get("apiProvider") != "firstParty":
        raise NotOnPlan(f"Claude Code is not signed in with a Claude plan. {how}")
    if not plan:
        raise NotOnPlan(f"Claude Code names no plan for this sign-in. {how}")
    return str(plan)


def ask(
    system: str, text: str, schema: Mapping[str, Any], model: str, effort: str, run: Run = subprocess.run
) -> tuple[object, dict[str, Any]]:
    """The reply that fits the schema (None if there is none), and what Claude Code says of the call."""
    command = [
        "claude", "-p", "Assess the report given on standard input.",
        "--model", model, "--effort", effort, "--system-prompt", system,
        "--output-format", "json", "--json-schema", json.dumps(schema),
        "--tools", "", "--strict-mcp-config", "--safe-mode", "--disable-slash-commands", "--no-session-persistence",
    ]  # fmt: skip
    with tempfile.TemporaryDirectory() as empty:  # no project, so no project notes or servers
        try:
            done = run(command, input=text, capture_output=True, text=True, env=environment(), cwd=empty,
                       timeout=TIMEOUT)  # fmt: skip
        except subprocess.TimeoutExpired:
            raise Stopped(f"no reply after {TIMEOUT} seconds") from None
    try:
        reply = json.loads(done.stdout)
    except ValueError:
        reply = None
    if not isinstance(reply, dict):
        raise Stopped((done.stderr or done.stdout).strip()[:300] or f"claude ended with code {done.returncode}")
    if reply.get("is_error") or (done.returncode and "structured_output" not in reply):
        raise Stopped(str(reply.get("result") or done.stderr or "unknown error").strip()[:300])
    used = reply.get("modelUsage")
    if isinstance(used, dict) and used and not any(str(name).startswith(model) for name in used):
        raise Stopped(f"{', '.join(map(str, used))} answered instead of {model}")
    about = {k: reply[k] for k in ("modelUsage", "usage", "total_cost_usd", "duration_ms", "num_turns") if k in reply}
    return reply.get("structured_output"), about
