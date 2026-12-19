"""Filesystem locations used across Lucid Alpha.

Defaults resolve against the project root (the directory holding
pyproject.toml). Each can be overridden with an environment variable, which
is how an installed package or a container points outputs elsewhere.

    LUCID_HOME          project root            (default: auto-detected)
    LUCID_DATA_DIR      data/                   calibration records, caches
    LUCID_CACHE_DIR     data/cache/             downloaded market-data snapshots
    LUCID_REPORTS_DIR   reports/                run artifacts, trial + lesson logs
"""
from __future__ import annotations

import os
from pathlib import Path


def _project_root() -> Path:
    env = os.environ.get("LUCID_HOME")
    if env:
        return Path(env).expanduser().resolve()
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").exists():
            return parent
    return Path.cwd()


def _env_path(name: str, default: Path) -> Path:
    v = os.environ.get(name)
    return Path(v).expanduser().resolve() if v else default


PROJECT_ROOT = _project_root()
DATA_DIR = _env_path("LUCID_DATA_DIR", PROJECT_ROOT / "data")
CALIBRATION_DIR = DATA_DIR / "calibration"
CACHE_DIR = _env_path("LUCID_CACHE_DIR", DATA_DIR / "cache")
REPORTS_DIR = _env_path("LUCID_REPORTS_DIR", PROJECT_ROOT / "reports")
RUNS_DIR = REPORTS_DIR / "runs"
AGENT_SESSIONS_DIR = REPORTS_DIR / "agent_sessions"
