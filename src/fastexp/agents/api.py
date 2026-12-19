"""FastAPI router for the agent layer (mounted by fastexp.server).

    GET  /agents                                reference Agents panel (static/agents.html)
    GET  /api/v1/agents                         backends, personas, defaults
    GET  /api/v1/agents/tools                   tool specs (name, description, input_schema)
    POST /api/v1/agents/sessions                start a session
    GET  /api/v1/agents/sessions                list sessions
    GET  /api/v1/agents/sessions/{id}           status + full event log
    POST /api/v1/agents/sessions/{id}/message   follow-up turn
    POST /api/v1/agents/sessions/{id}/stop      stop after the current tool call
    WS   /api/v1/ws/agents/{id}                 live event stream (replays history first)
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from .backends import anthropic_status
from .personas import PERSONAS
from .runtime import TERMINAL, SessionManager
from .tools import DATASETS, MODES, NEUTRALIZATIONS, UNIVERSES, tool_specs

router = APIRouter()
AGENTS_PAGE = Path(__file__).resolve().parent.parent / "web" / "static" / "agents.html"
SESSIONS = SessionManager()
RUNS_DIR = None  # set by fastexp.server so agents write where the Studio reads


class SessionContext(BaseModel):
    expression: str | None = Field(None, max_length=2000)
    run_id: str | None = Field(None, max_length=128)


class CreateSession(BaseModel):
    goal: str = Field("", max_length=4000)
    persona: str = "researcher"
    backend: str = "auto"
    max_steps: int = Field(12, ge=1, le=40)
    max_simulations: int = Field(8, ge=0, le=50)
    dataset: str = "synthetic"
    seed: int = 11
    mode: str = "fast_gate"
    universe: str | None = None
    neutralization: str | None = None
    truncation: float | None = None
    decay: int | None = None
    include_private: bool = False
    context: SessionContext = Field(default_factory=SessionContext)


class FollowUp(BaseModel):
    text: str = Field(..., min_length=1, max_length=4000)


def _err(code, msg):
    return JSONResponse(status_code=code, content={"error": msg})


@router.get("/agents", include_in_schema=False)
async def agents_page():
    return FileResponse(str(AGENTS_PAGE))


@router.get("/api/v1/agents")
async def agents_info():
    claude = anthropic_status()
    return {
        "backends": {"anthropic": claude, "offline": {"available": True}},
        "default_backend": "anthropic" if claude["available"] else "offline",
        "personas": [p.public() for p in PERSONAS.values()],
        "limits": {"max_steps": 40, "max_simulations": 50},
    }


@router.get("/api/v1/agents/tools")
async def agents_tools():
    return {"tools": tool_specs()}


@router.post("/api/v1/agents/sessions")
async def create_session(req: CreateSession):
    if req.persona not in PERSONAS:
        return _err(422, f"persona must be one of {sorted(PERSONAS)}")
    if req.dataset not in DATASETS:
        return _err(422, f"dataset must be one of {list(DATASETS)}")
    if req.mode not in MODES:
        return _err(422, f"mode must be one of {list(MODES)}")
    if req.universe and req.universe not in UNIVERSES:
        return _err(422, f"universe must be one of {list(UNIVERSES)}")
    if req.neutralization and req.neutralization not in NEUTRALIZATIONS:
        return _err(422, f"neutralization must be one of {list(NEUTRALIZATIONS)}")
    if not req.goal.strip() and not (req.context.expression or req.context.run_id):
        return _err(422, "give a goal, or a context expression / run_id")
    try:
        kw = {}
        if RUNS_DIR is not None:
            kw["runs_dir"] = RUNS_DIR
        s = SESSIONS.create(
            goal=req.goal, persona=req.persona, backend=req.backend,
            max_steps=req.max_steps, max_simulations=req.max_simulations,
            dataset=req.dataset, seed=req.seed, mode=req.mode,
            settings={"universe": req.universe, "neutralization": req.neutralization,
                      "truncation": req.truncation, "decay": req.decay},
            context=req.context.model_dump(exclude_none=True),
            include_private=req.include_private, persist=True, **kw)
    except ValueError as exc:
        return _err(422, str(exc))
    SESSIONS.run_in_thread(s, s.run)
    return {"session_id": s.id, "status": s.status, "backend": s.backend_kind,
            "persona": s.persona.id}


@router.get("/api/v1/agents/sessions")
async def list_sessions():
    return {"sessions": [s.snapshot(with_events=False) for s in SESSIONS.list()]}


@router.get("/api/v1/agents/sessions/{sid}")
async def get_session(sid: str):
    s = SESSIONS.get(sid)
    if not s:
        return _err(404, "session not found")
    return s.snapshot()


@router.post("/api/v1/agents/sessions/{sid}/message")
async def follow_up(sid: str, req: FollowUp):
    s = SESSIONS.get(sid)
    if not s:
        return _err(404, "session not found")
    if s.status in TERMINAL:
        return _err(409, f"session is {s.status}")
    if s.status in ("QUEUED", "RUNNING"):
        return _err(409, "session is still working; wait for it to go IDLE")
    s.status = "QUEUED"
    SESSIONS.run_in_thread(s, s.send, req.text)
    return {"session_id": s.id, "status": s.status}


@router.post("/api/v1/agents/sessions/{sid}/stop")
async def stop_session(sid: str):
    s = SESSIONS.get(sid)
    if not s:
        return _err(404, "session not found")
    if s.status in ("QUEUED", "RUNNING"):
        s.stop()
    else:
        s.close()
    return {"session_id": s.id, "status": s.status}


@router.websocket("/api/v1/ws/agents/{sid}")
async def ws_agent(ws: WebSocket, sid: str):
    await ws.accept()
    s = SESSIONS.get(sid)
    if not s:
        await ws.send_text(json.dumps({"type": "error", "text": "session not found"}))
        await ws.send_text(json.dumps({"type": "done", "status": "ERROR"}))
        await ws.close()
        return
    loop = asyncio.get_running_loop()
    q: asyncio.Queue = asyncio.Queue()

    def listener(ev):
        loop.call_soon_threadsafe(q.put_nowait, ev)

    history = s.subscribe(listener)
    last = 0
    try:
        for ev in history:
            await ws.send_text(json.dumps(ev, default=str))
            last = ev["seq"]
        while True:
            try:
                ev = await asyncio.wait_for(q.get(), timeout=15)
            except asyncio.TimeoutError:
                await ws.send_text(json.dumps({"type": "ping"}))
                continue
            if ev["seq"] <= last:
                continue
            last = ev["seq"]
            await ws.send_text(json.dumps(ev, default=str))
            if ev["type"] == "done":
                break
    except WebSocketDisconnect:
        pass
    finally:
        s.unsubscribe(listener)
