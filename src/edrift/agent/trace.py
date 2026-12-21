"""One JSON Lines file per investigation, under runs/ (git-ignored): what was sent once (system prompt, tools,
settings), then every model response (content, stop reason, usage, cost, time), every tool call (input, result or
error, time), every guardrail verdict, and the outcome. Enough to replay an investigation and to classify its
failures without calling the model again."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def dump(obj: object) -> Any:
    """SDK objects (pydantic models) and plain data, as JSON-ready data."""
    model_dump = getattr(obj, "model_dump", None)
    if callable(model_dump):
        return model_dump(mode="json", exclude_none=True)
    if isinstance(obj, dict):
        return {str(k): dump(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [dump(v) for v in obj]
    return obj


class Trace:
    def __init__(self, path: Path | None) -> None:
        """path None: keep nothing (tests)."""
        self.path = path
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("", encoding="utf-8")

    def write(self, event: str, **fields: object) -> None:
        if self.path is None:
            return
        line = {"event": event, "at": datetime.now(UTC).isoformat(), **{k: dump(v) for k, v in fields.items()}}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(line, ensure_ascii=False, default=str) + "\n")
