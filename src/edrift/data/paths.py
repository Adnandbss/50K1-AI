"""Where raw datasets live. They are downloaded once and never committed."""

from __future__ import annotations

import os
from pathlib import Path

ENV_VAR = "EDRIFT_DATA_DIR"


def data_dir() -> Path:
    """`EDRIFT_DATA_DIR` if set, else `data/raw` at the repository root."""
    configured = os.environ.get(ENV_VAR)
    if configured:
        return Path(configured).expanduser()
    return Path(__file__).resolve().parents[3] / "data" / "raw"
