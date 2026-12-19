"""Environment loading: a dependency-free `.env` reader.

`load_env()` reads KEY=VALUE lines from `<project root>/.env` (see
`.env.example`) into `os.environ` without overriding variables that are
already set. Entry points (CLI, Studio server, MCP server) call it once at
start-up; library code never does.
"""
from __future__ import annotations

import os
from pathlib import Path

from lucid_alpha.core.paths import PROJECT_ROOT


def load_env(path: str | os.PathLike | None = None) -> dict:
    p = Path(path) if path else PROJECT_ROOT / ".env"
    loaded = {}
    if not p.is_file():
        return loaded
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip().removeprefix("export ").strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value
            loaded[key] = value
    return loaded
