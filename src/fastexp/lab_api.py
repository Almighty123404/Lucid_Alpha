"""Lucid Alpha lab API: read-only views over every artifact the pipeline writes,
plus job launchers for the long-running research entry points.

This router backs the Lab website (fastexp/web/static). Like the rest of the
Web Studio it never changes simulation math or gate logic:

- Read endpoints only parse files the engine already writes
  (reports/runs/<id>/*, reports/round_*.json, leaderboard.json, lessons.jsonl,
  runs.jsonl, trials.jsonl, gp_campaign.json, walkforward.json,
  data/calibration/records.jsonl, docs/risk_register.json) or call pure helpers
  (fastexpr.parse, config constants, calibration summaries).
- Long jobs (competition rounds, GP campaign, walk-forward) are spawned as
  subprocesses through the same JobManager as simulations, so they stream to
  the same WebSocket log endpoint and can be stopped the same way.

Endpoints (all under /api/v1/lab):
    GET  /overview                 counts for the home screen
    POST /parse                    parse + lint an expression server-side
    GET  /runs/{run_id}            manifest, summary, gates, provenance, files, audit
    GET  /runs/{run_id}/series     equity / drawdown / exposures as columns
    GET  /compare?a=..&b=..        metric deltas + gates side by side
    GET  /config                   frozen gates, cutoffs, defaults, execution, universes
    GET  /competition              rounds, leaderboard, lessons, competition history
    POST /competition              start `python -m lucid_alpha N [--real]` as a job
    GET  /teams                    agent teams: ideators, optimizers, templates
    GET  /trials                   trial-registry counts by scope / dataset
    GET  /research                 GP campaign, walk-forward, brain notes, report.md
    POST /research/{script}        start gp_campaign or walkforward as a job
    GET  /calibration              paired records, bias summary, expected-real envelope
    GET  /risk-register            living model-risk register
    GET  /data                     field catalog, groups, providers (small seeded panel)
    POST /data/fidelity            synthetic-panel fidelity report (diagnostic only)
"""
import asyncio
import csv
import json
import os
import re
from functools import lru_cache
from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from lucid_alpha.core.paths import (  # noqa: E402
    CALIBRATION_DIR as CALIB_DIR, PROJECT_ROOT as REPO_ROOT, REPORTS_DIR, RUNS_DIR)
DOCS_DIR = REPO_ROOT / "docs"
RESULTS_DIR = DOCS_DIR / "results"

RUN_ID_RE = re.compile(r"^[A-Za-z0-9_\-]+$")
REQUIRED_FILES = ["manifest.json", "summary.json", "metrics.csv", "yearly.csv",
                  "periods.csv", "equity_curve.csv", "drawdown.csv", "exposures.csv",
                  "gates.json", "provenance.json", "report.html", "dashboard.html"]

router = APIRouter(prefix="/api/v1/lab")


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _read_json(path, default=None):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def _read_jsonl(path, limit=None):
    out = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except ValueError:
                    continue
    except OSError:
        return out
    if limit is not None:
        out = out[-limit:]
    return out


def _num(v):
    if v is None or v == "":
        return None
    try:
        f = float(v)
    except ValueError:
        return v
    return f if f == f else None


def _read_csv_columns(path):
    cols = {}
    try:
        with open(path, encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                for k, v in row.items():
                    cols.setdefault(k, []).append(v if k == "date" else _num(v))
    except OSError:
        return {}
    return cols


def _run_dir(run_id):
    if not run_id or not RUN_ID_RE.match(run_id):
        return None
    d = RUNS_DIR / run_id
    return d if (d / "manifest.json").exists() else None


def _audit(run_dir, manifest, prov):
    """Same checks as `fastexp.cli audit`, returned as data."""
    missing = [r for r in REQUIRED_FILES if not (run_dir / r).exists()]
    leak = bool(prov and prov.get("expression") and not manifest.get("private_data"))
    try:
        from lucid_alpha.reporting import validate_manifest
        validate_manifest(manifest)
        manifest_ok, manifest_error = True, None
    except Exception as exc:  # noqa: BLE001 - surfaced to the UI verbatim
        manifest_ok, manifest_error = False, str(exc)
    return {"files_present": len(REQUIRED_FILES) - len(missing),
            "files_required": len(REQUIRED_FILES), "missing": missing,
            "private": bool(manifest.get("private_data")), "leak": leak,
            "manifest_ok": manifest_ok, "manifest_error": manifest_error,
            "verdict": "PASS" if (not missing and not leak and manifest_ok) else "FAIL"}


def _clean(o):
    """Replace NaN/inf (which the engine writes into some JSON) with None."""
    if isinstance(o, float):
        return o if o == o and o not in (float("inf"), float("-inf")) else None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


def _bad(msg, code=422):
    return JSONResponse(status_code=code, content={"error": msg})


# --------------------------------------------------------------------------
# overview
# --------------------------------------------------------------------------
@router.get("/overview")
async def overview():
    counts = {"PASS": 0, "FAIL": 0, "BLOCKED": 0, "ERROR": 0}
    n_runs = 0
    latest = None
    if RUNS_DIR.exists():
        for d in sorted(RUNS_DIR.iterdir(), reverse=True):
            m = _read_json(d / "manifest.json")
            if not m:
                continue
            n_runs += 1
            counts[m.get("status", "ERROR")] = counts.get(m.get("status", "ERROR"), 0) + 1
            if latest is None:
                latest = m.get("run_id", d.name)
    rounds = sorted(REPORTS_DIR.glob("round_*.json")) if REPORTS_DIR.exists() else []
    rr = _read_json(DOCS_DIR / "risk_register.json", {}) or {}
    open_risks = sum(1 for e in rr.get("entries", []) if e.get("status") not in ("validated", "closed"))
    from lucid_alpha.core.config import GATE_VERSION, CONFIG_VERSION
    return {"runs": n_runs, "status_counts": counts, "latest_run": latest,
            "competition_rounds": len(rounds),
            "trials": sum(1 for _ in _read_jsonl(REPORTS_DIR / "trials.jsonl")),
            "calibration_records": len(_read_jsonl(CALIB_DIR / "records.jsonl")),
            "open_risks": open_risks, "risk_entries": len(rr.get("entries", [])),
            "gate_version": GATE_VERSION, "config_version": CONFIG_VERSION}


# --------------------------------------------------------------------------
# expression parsing / lint
# --------------------------------------------------------------------------
class ParseRequest(BaseModel):
    expression: str = Field(..., min_length=1, max_length=20000)


@router.post("/parse")
async def parse_expression(req: ParseRequest):
    from lucid_alpha.engine.fastexpr import WQError, parse_program, field_names, iter_nodes, Call
    from lucid_alpha.research.agents import node_count, dimension_check, skeleton_of
    try:
        bindings, final = parse_program(req.expression)
    except WQError as exc:
        return {"ok": False, "error": str(exc)}
    except Exception as exc:  # noqa: BLE001 - parser guard errors (depth, etc.)
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    nodes = [final] + [b.expr for b in bindings]
    locals_ = {b.name for b in bindings}
    fields, ops = set(), set()
    for n in nodes:
        fields |= field_names(n)
        ops |= {x.name for x in iter_nodes(n) if isinstance(x, Call)}
    fields -= locals_
    try:
        from lucid_alpha.stats.calibration import family_of_expression
        family = family_of_expression(req.expression)
    except Exception:  # noqa: BLE001
        family = None
    nc = node_count(req.expression) if not bindings else sum(
        1 for n in nodes for _ in iter_nodes(n))
    return {"ok": True, "fields": sorted(fields), "operators": sorted(ops),
            "locals": sorted(locals_), "node_count": nc,
            "dimension_issues": dimension_check(req.expression),
            "skeleton": skeleton_of(req.expression) if not bindings else None,
            "family": family}


# --------------------------------------------------------------------------
# runs
# --------------------------------------------------------------------------
@router.get("/runs/{run_id}")
async def run_detail(run_id: str):
    d = _run_dir(run_id)
    if d is None:
        return _bad("run not found", 404)
    manifest = _read_json(d / "manifest.json", {})
    summary = _read_json(d / "summary.json", {})
    gates = _read_json(d / "gates.json", {})
    prov = _read_json(d / "provenance.json", {}) or {}
    files = sorted(str(p.relative_to(d)).replace(os.sep, "/")
                   for p in d.rglob("*") if p.is_file())
    public_prov = dict(prov)
    if not manifest.get("private_data"):
        public_prov["expression"] = None
    return _clean({"run_id": run_id, "manifest": manifest, "summary": summary,
                   "gates": gates, "provenance": public_prov, "files": files,
                   "audit": _audit(d, manifest, prov)})


@router.get("/runs/{run_id}/series")
async def run_series(run_id: str):
    d = _run_dir(run_id)
    if d is None:
        return _bad("run not found", 404)
    return {"equity": _read_csv_columns(d / "equity_curve.csv"),
            "drawdown": _read_csv_columns(d / "drawdown.csv"),
            "exposures": _read_csv_columns(d / "exposures.csv")}


@router.get("/compare")
async def compare(a: str, b: str):
    da, db = _run_dir(a), _run_dir(b)
    if da is None or db is None:
        return _bad("both runs must exist", 404)
    sa, sb = _read_json(da / "summary.json", {}), _read_json(db / "summary.json", {})
    ma, mb = sa.get("metrics", {}), sb.get("metrics", {})
    rows = []
    for k in sorted(set(ma) | set(mb)):
        va, vb = ma.get(k), mb.get(k)
        delta = None
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
            delta = round(float(va) - float(vb), 4)
        rows.append({"metric": k, "a": va, "b": vb, "delta": delta})
    return _clean({"a": {"run_id": a, "manifest": _read_json(da / "manifest.json", {}),
                  "gates": _read_json(da / "gates.json", {}), "periods": sa.get("periods"),
                  "extra": sa.get("extra")},
            "b": {"run_id": b, "manifest": _read_json(db / "manifest.json", {}),
                  "gates": _read_json(db / "gates.json", {}), "periods": sb.get("periods"),
                  "extra": sb.get("extra")},
            "rows": rows})


# --------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------
@router.get("/config")
async def config_view():
    from lucid_alpha.core import config as C
    from lucid_alpha.stats.selection import DSR_PROMOTE
    return {"config_version": C.CONFIG_VERSION, "gate_version": C.GATE_VERSION,
            "gate_invariants": C.GATE_INVARIANTS, "cutoffs": C.CUTOFFS,
            "default_settings": C.DEFAULT_SETTINGS,
            "neutralization_by_dataset": C.NEUTRALIZATION_BY_DATASET,
            "universes": C.UNIVERSES, "regions": C.SUPPORTED_REGIONS,
            "execution": C.DEFAULT_EXECUTION, "dsr_promote": DSR_PROMOTE,
            "provenance_tags": {"sourced": C.SOURCED, "approx": C.APPROX}}


# --------------------------------------------------------------------------
# competition + agents
# --------------------------------------------------------------------------
def _round_no(p):
    m = re.search(r"round_(\d+)\.json$", p.name)
    return int(m.group(1)) if m else 0


@router.get("/competition")
async def competition():
    rounds = []
    if REPORTS_DIR.exists():
        for p in sorted(REPORTS_DIR.glob("round_*.json"), key=_round_no):
            r = _read_json(p)
            if not r:
                continue
            for t in r.get("teams", []):
                rep = t.get("report") or {}
                rep.pop("_report", None)
                for rp in t.get("rescue_pool") or []:
                    rp.pop("pnl", None)
            rounds.append(r)
    return _clean({"rounds": rounds,
                   "leaderboard": _read_json(REPORTS_DIR / "leaderboard.json", []),
                   "lessons": _read_jsonl(REPORTS_DIR / "lessons.jsonl", limit=400),
                   "history": _read_jsonl(REPORTS_DIR / "runs.jsonl", limit=100)})


@lru_cache(maxsize=1)
def _teams_payload():
    from lucid_alpha.research.agents import make_teams
    out = []
    for t in make_teams(seed=5):
        ide, opt = t["ideator"], t["optimizer"]
        out.append({
            "id": t["id"], "name": t["name"],
            "ideator": {"name": ide.name, "role": ide.role,
                        "templates": [{"name": n, "rationale": why,
                                       "parametric": callable(b),
                                       "example": b if isinstance(b, str) else None}
                                      for (n, b, why) in ide.templates]},
            "optimizer": {"name": opt.name, "role": opt.role,
                          "specialty": getattr(opt, "specialty", "")},
        })
    return out


@router.get("/teams")
async def teams():
    return {"teams": _teams_payload()}


@router.get("/trials")
async def trials():
    from lucid_alpha.stats.selection import DSR_PROMOTE
    by_scope = {}
    for t in _read_jsonl(REPORTS_DIR / "trials.jsonl"):
        scope = t.get("scope") or "default"
        s = by_scope.setdefault(scope, {"scope": scope, "n": 0, "passed": 0, "datasets": set()})
        s["n"] += 1
        s["passed"] += 1 if t.get("passed") else 0
        if t.get("dataset_id"):
            s["datasets"].add(t["dataset_id"][:12])
    rows = []
    for s in by_scope.values():
        rows.append({"scope": s["scope"], "n": s["n"], "passed": s["passed"],
                     "datasets": sorted(s["datasets"])})
    rows.sort(key=lambda r: -r["n"])
    return {"scopes": rows, "dsr_promote": DSR_PROMOTE}


# --------------------------------------------------------------------------
# research outputs
# --------------------------------------------------------------------------
@router.get("/research")
async def research():
    report_md = None
    try:
        report_md = (RESULTS_DIR / "report.md").read_text(encoding="utf-8")
    except OSError:
        pass
    return _clean({"gp_campaign": _read_json(REPORTS_DIR / "gp_campaign.json"),
                   "walkforward": _read_json(REPORTS_DIR / "walkforward.json"),
                   "brain_family": _read_json(RESULTS_DIR / "brain_family.json"),
                   "brain_round2": _read_json(RESULTS_DIR / "brain_round2.json"),
                   "report_md": report_md})


# --------------------------------------------------------------------------
# calibration + model risk
# --------------------------------------------------------------------------
@router.get("/calibration")
async def calibration_view():
    from lucid_alpha.stats import calibration as cal
    records = []
    for r in _read_jsonl(CALIB_DIR / "records.jsonl"):
        records.append({"expression": r.get("expression"),
                        "family": cal.family_of_expression(r.get("expression") or ""),
                        "real": r.get("real_metrics"), "predicted": r.get("predicted_metrics"),
                        "notes": r.get("notes", "")})
    try:
        adj = cal.expected_real_adjustment()
    except Exception as exc:  # noqa: BLE001
        adj = {"error": str(exc)}
    return _clean({"records": records, "summary": cal.summarize(), "adjustment": adj,
                   "schema": _read_json(CALIB_DIR / "schema.json")})


@router.get("/risk-register")
async def risk_register():
    return _read_json(DOCS_DIR / "risk_register.json", {"entries": []})


# --------------------------------------------------------------------------
# data catalog
# --------------------------------------------------------------------------
_FAMILY_RULES = [
    ("Price and volume", ("open", "high", "low", "close", "vwap", "volume", "returns", "adv",
                          "cap", "shares_out")),
    ("Options and volatility", ("implied_volatility", "iv_", "hv_", "historical_volatility",
                                "pcr", "put_call", "opt_open")),
    ("News and sentiment", ("buzz", "news", "snt_", "nws")),
    ("Analyst estimates", ("est_", "eps_surprise", "recommendation")),
    ("Short interest and insiders", ("short_interest", "days_to_cover", "borrow_fee", "insider")),
]


def _field_family(name):
    for fam, toks in _FAMILY_RULES:
        if any(name.startswith(t) or t in name for t in toks):
            return fam
    return "Fundamentals"


@lru_cache(maxsize=1)
def _data_payload():
    from lucid_alpha.data.data_gen import generate
    p = generate(seed=11, n_stocks=60)
    fields = [{"name": k, "family": _field_family(k),
               "pit": bool(p.knowledge_ts and k in p.knowledge_ts)} for k in sorted(p.fields)]
    vectors = [{"name": k, "dims": len(v)} for k, v in sorted(p.vector_fields.items())]
    return {"fields": fields, "vector_fields": vectors, "groups": sorted(p.groups),
            "date_start": str(p.dates[0]), "date_end": str(p.dates[-1]),
            "n_days": int(len(p.dates)),
            "providers": [
                {"id": "synthetic", "name": "Synthetic panel",
                 "detail": "Seeded generator (data_gen.py), 1,000 names, GJR-GARCH-t volatility, stress and bear regimes, ~2% annual delistings, PIT fundamentals, sparse news, tenor-graded options."},
                {"id": "real", "name": "Real market (yfinance)",
                 "detail": "Downloads ~200 names on demand and caches them under cache/. Fundamentals, news and options are synthetic overlays, not vendor data."},
                {"id": "sec", "name": "SEC Company Facts",
                 "detail": "Offline-first adapter (sec_pit.py) into append-only DuckDB tables; network use needs an explicit User-Agent with contact email."},
            ]}


@router.get("/data")
async def data_catalog():
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, _data_payload)


def _fidelity(n_stocks, seed):
    from lucid_alpha.data.data_gen import generate
    from lucid_alpha.validate import fidelity_report
    p = generate(seed=seed, n_stocks=n_stocks)
    kn = {k: (p.fields[k], v) for k, v in (p.knowledge_ts or {}).items() if k in p.fields}
    return fidelity_report(p.dates, p.fields, kn or None)


class FidelityRequest(BaseModel):
    n_stocks: int = Field(300, ge=50, le=1000)
    seed: int = 11


@router.post("/data/fidelity")
async def data_fidelity(req: FidelityRequest):
    loop = asyncio.get_running_loop()
    try:
        rep = await loop.run_in_executor(None, _fidelity, req.n_stocks, req.seed)
    except Exception as exc:  # noqa: BLE001 - leakage violations raise by design
        return {"error": f"{type(exc).__name__}: {exc}"}
    return _clean(json.loads(json.dumps(rep, default=lambda o: o.item() if hasattr(o, "item") else str(o))))


# --------------------------------------------------------------------------
# job launchers (competition + research scripts)
# --------------------------------------------------------------------------
class CompetitionRequest(BaseModel):
    rounds: int = Field(3, ge=1, le=20)
    real: bool = False


class ScriptRequest(BaseModel):
    population: int = Field(24, ge=4, le=200)
    generations: int = Field(2, ge=1, le=20)
    seed: int = Field(3, ge=0)


def _launch(kind, argv):
    from fastexp import server  # late import: server includes this router
    job = server.JOBS.create(kind, argv)
    asyncio.create_task(server._run_script(job, argv))
    return {"job_id": job["id"], "status": job["status"]}


@router.post("/competition")
async def start_competition(req: CompetitionRequest):
    argv = ["-m", "lucid_alpha", str(req.rounds)] + (["--real"] if req.real else [])
    return _launch("competition", argv)


@router.post("/research/{script}")
async def start_research(script: str, req: ScriptRequest | None = None):
    req = req or ScriptRequest()
    if script == "gp_campaign":
        argv = ["scripts/gp_campaign.py", str(req.population), str(req.generations), str(req.seed)]
    elif script == "walkforward":
        argv = ["scripts/walkforward.py"]
    else:
        return _bad("script must be gp_campaign or walkforward", 404)
    return _launch(script, argv)

