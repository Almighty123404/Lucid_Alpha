"""Run identity: engine version, expression hash, git state, environment, run ids and the manifest schema."""
import hashlib
import json
import subprocess
from lucid_alpha.core.config import GATE_VERSION as _GATE_VERSION, CONFIG_VERSION as _CONFIG_VERSION  # noqa: E402
from lucid_alpha.core.paths import PROJECT_ROOT as _PROJECT_ROOT  # noqa: E402


ENGINE_VERSION = "artifact-v1"


def hash_expr(expr):
    """SHA-256 of the raw expression string (privacy-preserving identity)."""
    return hashlib.sha256(str(expr).encode("utf-8")).hexdigest()


_REPO_DIR = str(_PROJECT_ROOT)


def git_sha():
    """HEAD of the Lucid Alpha checkout (not of the caller's cwd)."""
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                             text=True, check=True, timeout=5, cwd=_REPO_DIR)
        sha = out.stdout.strip()
        return sha if len(sha) == 40 else ""
    except Exception:
        return ""


def git_dirty():
    """True/False when the checkout has uncommitted changes; None if unknown."""
    try:
        out = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                             capture_output=True, text=True, check=True, timeout=5,
                             cwd=_REPO_DIR)
        return bool(out.stdout.strip())
    except Exception:
        return None


def _environment():
    import platform
    from importlib import metadata
    pkgs = {}
    for name in ("numpy", "numba", "duckdb", "yfinance"):
        try:
            pkgs[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pkgs[name] = None
    return {"python": platform.python_version(), "packages": pkgs}


def run_key(expr, settings, dataset_id, mode):
    """Content identity of a run: same expression + full settings + data + mode.

    Unlike run_id (a unique folder name per execution), run_key is identical
    for repeated executions of the same experiment, which lets batches skip
    work already done (``fastexp batch --resume``). Settings are normalised
    through SimulationSettings so defaults and explicit values hash the same.
    """
    from lucid_alpha.core.config import SimulationSettings
    try:
        full = SimulationSettings.from_dict(dict(settings or {})).to_dict()
    except (TypeError, ValueError):  # invalid settings still get a stable key
        full = dict(settings or {})
    blob = json.dumps({"e": str(expr), "s": full, "d": dataset_id or "", "m": str(mode)},
                      sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def make_run_id(expr_hash, ts=None):
    import datetime as _dt
    ts = ts or _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%d_%H%M%S")
    return f"{ts}_{expr_hash[:8]}"


def _status(rep):
    if rep.get("error"):
        return "ERROR"
    return "PASS" if rep.get("passed") else "FAIL"


def _manifest(rep, expr, seed, mode, include_private, run_id):
    st = rep.get("settings") or {}
    return {
        "run_id": run_id,
        "git_sha": git_sha(),
        "dataset_id": rep.get("dataset_id", "") or "",
        "expression_hash": hash_expr(expr),
        "settings": {
            "universe": st.get("universe", ""),
            "neutralization": st.get("neutralization", ""),
            "truncation": float(st.get("truncation", 0.0)),
            "pasteurization": str(st.get("pasteurization", "ON")).upper() == "ON",
        },
        "seed": int(seed),
        "mode": str(mode),
        "created_at": _iso_now(),
        "private_data": bool(include_private),
        "status": _status(rep),
        "run_key": run_key(expr, st, rep.get("dataset_id", ""), mode),
        "labels": _labels(rep, include_private),
        # Everything below is needed to reproduce the run exactly; the compact
        # "settings" block above is kept unchanged for existing readers.
        "simulation_settings": dict(st),
        "exec_settings": rep.get("exec_settings"),
        "unevaluated_gates": list(rep.get("unevaluated_gates", [])),
        "gate_window": rep.get("gate_window"),
        "gate_version": _GATE_VERSION,
        "config_version": _CONFIG_VERSION,
        "engine_version": ENGINE_VERSION,
        "git_dirty": git_dirty(),
        "environment": _environment(),
    }


def _labels(rep, include_private):
    """Optional name/family (always) and hypothesis (private runs only)."""
    lab = rep.get("labels") or {}
    out = {k: str(lab[k]) for k in ("name", "family") if lab.get(k)}
    if include_private and lab.get("hypothesis"):
        out["hypothesis"] = str(lab["hypothesis"])
    return out


def _iso_now():
    import datetime as _dt
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


def validate_manifest(m):
    """Strict contract check; raises ValueError naming the first violation."""
    req_str = ("run_id", "git_sha", "dataset_id", "expression_hash",
               "mode", "created_at", "status")
    for k in req_str:
        if not isinstance(m.get(k), str):
            raise ValueError(f"manifest.{k} must be a string")
    if len(m["expression_hash"]) != 64:
        raise ValueError("manifest.expression_hash must be SHA-256 (64 hex)")
    for k in ("seed",):
        if not isinstance(m.get(k), int):
            raise ValueError(f"manifest.{k} must be an integer")
    for k in ("private_data",):
        if not isinstance(m.get(k), bool):
            raise ValueError(f"manifest.{k} must be boolean")
    if m["status"] not in ("PASS", "FAIL", "BLOCKED", "ERROR"):
        raise ValueError("manifest.status must be PASS|FAIL|BLOCKED|ERROR")
    if not isinstance(m.get("settings"), dict):
        raise ValueError("manifest.settings must be a dict")
    return True
