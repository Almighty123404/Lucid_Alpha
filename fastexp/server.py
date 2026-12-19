"""Fastexp Web Studio — local-first FastAPI service over the artifact engine.

Non-invasive by design:
- It never imports or alters the simulation math. It shells out to the same
  CLI (`python -m fastexp.cli ...`) a user would run by hand, so every run
  produces the exact same immutable `reports/runs/<run_id>/` directory.
- Long-running simulations are spawned as asyncio subprocesses; their
  stdout/stderr is streamed to the browser over a WebSocket.

Run it:

    python -m fastexp.server            # http://127.0.0.1:8000
    python -m fastexp.server --port 9000

Endpoints (Phase 1):
    GET  /                              -> studio UI
    POST /api/v1/simulate               -> start a single-expression run
    POST /api/v1/batch                  -> start a batch (list of expressions)
    GET  /api/v1/runs                   -> list artifact runs
    GET  /api/v1/jobs/{job_id}          -> poll a job (status + run ids)
    GET  /api/v1/ws/logs/{job_id}       -> WebSocket live log stream
    POST /api/v1/runs/stop              -> terminate a running job
    GET  /api/v1/operators              -> operator registry (autocomplete/docs)
    GET  /api/v1/templates              -> preset alpha templates
    /api/v1/agents/*, WS /api/v1/ws/agents/{id} -> agent sessions (fastexp/agents/api.py)
    /static/* and /reports/*            -> UI assets and generated artifacts
"""
import asyncio
import json
import os
import sys
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, File, UploadFile, Form
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = REPO_ROOT / "reports" / "runs"
WEB_DIR = Path(__file__).resolve().parent / "web" / "static"

TERMINAL = {"PASS", "FAIL", "BLOCKED", "ERROR", "STOPPED"}
DATASETS = ["synthetic", "real"]
MODES = ["fast_gate", "high_fidelity"]
UNIVERSES = ["TOP3000", "TOP1000", "TOP500", "TOP200"]
NEUTRALIZATIONS = ["NONE", "MARKET", "SECTOR", "INDUSTRY", "SUBINDUSTRY", "COUNTRY", "EXCHANGE"]


from .registry import OPERATORS, FIELDS, TEMPLATES  # noqa: E402,F401  (re-exported)


# --------------------------------------------------------------------------
# Job manager (async subprocess orchestration)
# --------------------------------------------------------------------------
class JobManager:
    def __init__(self):
        self.jobs = {}

    def create(self, kind, args):
        job_id = uuid.uuid4().hex[:12]
        job = {
            "id": job_id, "kind": kind, "args": args, "status": "QUEUED",
            "created_at": time.time(), "proc": None, "logs": [],
            "queues": set(), "run_ids": [], "returncode": None,
            "before": self._snapshot(),
        }
        self.jobs[job_id] = job
        return job

    @staticmethod
    def _snapshot():
        return set(os.listdir(RUNS_DIR)) if RUNS_DIR.exists() else set()

    def publish(self, job, level, text):
        entry = {"ts": time.time(), "level": level, "text": text}
        job["logs"].append(entry)
        for q in list(job["queues"]):
            q.put_nowait(entry)

    def subscribe(self, job):
        q = asyncio.Queue()
        job["queues"].add(q)
        return q


JOBS = JobManager()


def _manifest_status(run_dir):
    m = run_dir / "manifest.json"
    if not m.exists():
        return None
    try:
        return json.loads(m.read_text(encoding="utf-8")).get("status")
    except Exception:
        return None


def _new_run_ids(job):
    after = JOBS._snapshot()
    new = [d for d in (after - job["before"]) if (RUNS_DIR / d / "manifest.json").exists()]
    new.sort()
    return new


async def _pump(stream, level, job):
    while True:
        line = await stream.readline()
        if not line:
            break
        text = line.decode("utf-8", errors="replace").rstrip("\n")
        if text:
            JOBS.publish(job, level, text)


async def _run_cli(job, args):
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    cmd = [sys.executable, "-u", "-m", "fastexp.cli", *args]
    JOBS.publish(job, "SYSTEM", " ".join(cmd))
    job["status"] = "RUNNING"
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd, cwd=str(REPO_ROOT), env=env,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    except Exception as exc:
        JOBS.publish(job, "ERROR", f"failed to start process: {exc}")
        job["status"] = "ERROR"
        job["returncode"] = -1
        return
    job["proc"] = proc
    await asyncio.gather(_pump(proc.stdout, "INFO", job),
                         _pump(proc.stderr, "STDERR", job))
    rc = await proc.wait()
    job["proc"] = None
    job["returncode"] = rc
    job["run_ids"] = _new_run_ids(job)
    if rc != 0:
        job["status"] = "ERROR"
    else:
        statuses = [_manifest_status(RUNS_DIR / r) for r in job["run_ids"]]
        statuses = [s for s in statuses if s]
        if any(s == "PASS" for s in statuses):
            job["status"] = "PASS"
        elif any(s == "BLOCKED" for s in statuses):
            job["status"] = "BLOCKED"
        elif statuses and all(s == "FAIL" for s in statuses):
            job["status"] = "FAIL"
        elif not statuses:
            job["status"] = "ERROR"
        else:
            job["status"] = "ERROR"
    JOBS.publish(job, "SYSTEM",
                 f"finished rc={rc} status={job['status']} runs={job['run_ids']}")


# --------------------------------------------------------------------------
# Pydantic request models
# --------------------------------------------------------------------------
class SimulateRequest(BaseModel):
    expression: str = Field(..., min_length=1)
    dataset: str = "synthetic"
    mode: str = "fast_gate"
    seed: int = 11
    universe: str | None = None
    neutralization: str | None = None
    truncation: float | None = None
    decay: int | None = None
    include_private: bool = False


class BatchRequest(BaseModel):
    expressions: list[str] = Field(..., min_length=1)
    dataset: str = "synthetic"
    mode: str = "fast_gate"
    seed: int = 11
    universe: str | None = None
    neutralization: str | None = None
    truncation: float | None = None
    decay: int | None = None
    include_private: bool = False


class StopRequest(BaseModel):
    job_id: str


def _validate_common(dataset, mode, universe, neutralization, truncation, decay):
    if dataset not in DATASETS:
        raise ValueError(f"dataset must be one of {DATASETS}")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if universe is not None and universe not in UNIVERSES:
        raise ValueError(f"universe must be one of {UNIVERSES}")
    if neutralization is not None and neutralization not in NEUTRALIZATIONS:
        raise ValueError(f"neutralization must be one of {NEUTRALIZATIONS}")
    if truncation is not None and not (0.0 <= truncation <= 1.0):
        raise ValueError("truncation must be in [0,1]")
    if decay is not None and decay < 0:
        raise ValueError("decay must be >= 0")


def _common_args(payload):
    args = ["--seed", str(int(payload.get("seed", 11))),
            "--dataset", payload.get("dataset", "synthetic"),
            "--mode", payload.get("mode", "fast_gate")]
    if payload.get("universe"):
        args += ["--universe", payload["universe"]]
    if payload.get("neutralization"):
        args += ["--neutralization", payload["neutralization"]]
    if payload.get("truncation") is not None:
        args += ["--truncation", str(float(payload["truncation"]))]
    if payload.get("decay") is not None:
        args += ["--decay", str(int(payload["decay"]))]
    if payload.get("include_private"):
        args += ["--include-private"]
    args += ["--output", str(RUNS_DIR)]
    return args


# --------------------------------------------------------------------------
# App + routes
# --------------------------------------------------------------------------
app = FastAPI(title="Fastexp Web Studio", version="1.0.0")


@app.get("/")
async def index():
    return FileResponse(str(WEB_DIR / "index.html"))


@app.get("/api/v1/operators")
async def operators():
    return {"operators": OPERATORS, "fields": FIELDS}


@app.get("/api/v1/templates")
async def templates():
    return {"templates": TEMPLATES}


@app.post("/api/v1/simulate")
async def simulate(req: SimulateRequest):
    try:
        _validate_common(req.dataset, req.mode, req.universe, req.neutralization,
                         req.truncation, req.decay)
    except ValueError as exc:
        return JSONResponse(status_code=422, content={"error": str(exc)})
    args = ["simulate", "--expr", req.expression] + _common_args(req.model_dump())
    job = JOBS.create("simulate", args)
    asyncio.create_task(_run_cli(job, args))
    return {"job_id": job["id"], "status": job["status"]}


@app.post("/api/v1/batch")
async def batch(req: BatchRequest):
    try:
        _validate_common(req.dataset, req.mode, req.universe, req.neutralization,
                         req.truncation, req.decay)
    except ValueError as exc:
        return JSONResponse(status_code=422, content={"error": str(exc)})
    return _start_batch(req.expressions, req.model_dump())


def _parse_batch_text(raw, filename=""):
    """Extract expressions from an uploaded .txt (one per line) or .jsonl file."""
    exprs = []
    if filename.lower().endswith(".jsonl"):
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            e = rec.get("expression") or rec.get("expr")
            if e:
                exprs.append(e)
    else:
        exprs = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    return exprs


def _start_batch(expressions, payload):
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = RUNS_DIR / f"_batch_{uuid.uuid4().hex[:8]}.jsonl"
    with open(tmp, "w", encoding="utf-8") as f:
        for i, e in enumerate(expressions):
            f.write(json.dumps({"name": f"batch_{i}", "expression": e}) + "\n")
    args = ["batch", "--input", str(tmp)] + _common_args(payload)
    job = JOBS.create("batch", args)
    asyncio.create_task(_run_cli(job, args))
    return {"job_id": job["id"], "status": job["status"]}


@app.post("/api/v1/batch/upload")
async def batch_upload(file: UploadFile = File(...),
                       dataset: str = Form("synthetic"),
                       mode: str = Form("fast_gate"),
                       seed: int = Form(11),
                       universe: str | None = Form(None),
                       neutralization: str | None = Form(None),
                       truncation: float | None = Form(None),
                       decay: int | None = Form(None),
                       include_private: bool = Form(False)):
    try:
        _validate_common(dataset, mode, universe, neutralization, truncation, decay)
    except ValueError as exc:
        return JSONResponse(status_code=422, content={"error": str(exc)})
    raw = (await file.read()).decode("utf-8", errors="replace")
    exprs = _parse_batch_text(raw, file.filename or "")
    if not exprs:
        return JSONResponse(status_code=422, content={"error": "no expressions found in upload"})
    payload = {"dataset": dataset, "mode": mode, "seed": seed, "universe": universe,
               "neutralization": neutralization, "truncation": truncation,
               "decay": decay, "include_private": include_private}
    return _start_batch(exprs, payload)


@app.get("/api/v1/jobs/{job_id}")
async def job_status(job_id: str):
    job = JOBS.jobs.get(job_id)
    if not job:
        return JSONResponse(status_code=404, content={"error": "job not found"})
    return {"job_id": job_id, "status": job["status"], "kind": job["kind"],
            "returncode": job["returncode"], "run_ids": job["run_ids"]}


@app.get("/api/v1/jobs")
async def list_jobs():
    out = []
    for j in sorted(JOBS.jobs.values(), key=lambda x: x["created_at"], reverse=True):
        out.append({
            "job_id": j["id"], "kind": j["kind"], "status": j["status"],
            "created_at": j["created_at"], "returncode": j["returncode"],
            "run_ids": j["run_ids"],
        })
    return {"jobs": out}


@app.get("/api/v1/runs")
async def list_runs():
    out = []
    if not RUNS_DIR.exists():
        return {"runs": out}
    for d in sorted(RUNS_DIR.iterdir(), reverse=True):
        m = d / "manifest.json"
        if not m.exists():
            continue
        try:
            man = json.loads(m.read_text(encoding="utf-8"))
        except Exception:
            continue
        out.append({
            "run_id": man.get("run_id", d.name),
            "status": man.get("status"),
            "dataset_id": man.get("dataset_id"),
            "seed": man.get("seed"),
            "mode": man.get("mode"),
            "private_data": man.get("private_data"),
            "created_at": man.get("created_at"),
            "expression_hash": (man.get("expression_hash") or "")[:12],
        })
    return {"runs": out}


@app.post("/api/v1/runs/stop")
async def stop_run(req: StopRequest):
    job = JOBS.jobs.get(req.job_id)
    if not job:
        return JSONResponse(status_code=404, content={"error": "job not found"})
    proc = job.get("proc")
    if proc is not None and proc.returncode is None:
        try:
            proc.terminate()
        except ProcessLookupError:
            pass
        JOBS.publish(job, "SYSTEM", "terminate signal sent")
        job["status"] = "STOPPED"
    return {"job_id": req.job_id, "status": job["status"]}


@app.websocket("/api/v1/ws/logs/{job_id}")
async def ws_logs(ws: WebSocket, job_id: str):
    await ws.accept()
    job = JOBS.jobs.get(job_id)
    if not job:
        await ws.send_text(json.dumps({"level": "SYSTEM", "text": "job not found", "done": True}))
        await ws.close()
        return
    q = JOBS.subscribe(job)
    done_sent = False
    try:
        for e in list(job["logs"]):
            await ws.send_text(json.dumps({**e, "done": False}))
        while True:
            while True:
                try:
                    e = q.get_nowait()
                except asyncio.QueueEmpty:
                    break
                await ws.send_text(json.dumps({**e, "done": False}))
            terminal = job["status"] in TERMINAL
            if terminal and q.empty():
                if not done_sent:
                    await ws.send_text(json.dumps({
                        "level": "SYSTEM", "text": "", "done": True,
                        "status": job["status"], "run_ids": job["run_ids"]}))
                    done_sent = True
                    break
            try:
                e = await asyncio.wait_for(q.get(), timeout=10)
                await ws.send_text(json.dumps({**e, "done": False}))
            except asyncio.TimeoutError:
                await ws.send_text(json.dumps({"level": "PING", "text": "", "done": False}))
    except WebSocketDisconnect:
        pass
    finally:
        job["queues"].discard(q)


# Agent layer: personas + pipeline tools + live event stream (fastexp/agents/api.py).
from .agents import api as _agents_api  # noqa: E402
_agents_api.RUNS_DIR = str(RUNS_DIR)
app.include_router(_agents_api.router)

# Mount static assets and generated run artifacts (after routes so they don't shadow them).
RUNS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")
app.mount("/reports", StaticFiles(directory=str(RUNS_DIR)), name="reports")


def main():
    import argparse
    import uvicorn
    ap = argparse.ArgumentParser(prog="fastexp.server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ns = ap.parse_args()
    print(f"Fastexp Web Studio -> http://{ns.host}:{ns.port}")
    uvicorn.run("fastexp.server:app", host=ns.host, port=ns.port, reload=False)


if __name__ == "__main__":
    main()
