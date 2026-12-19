"""Agent session runtime: one research conversation over the pipeline tools.

An `AgentSession` owns a persona, a backend, a `ToolContext` (data, budget,
in-memory reports) and an append-only event log. Every step is emitted as a
structured event, so the Web Studio, the CLI, the SDK and tests consume the
same stream:

    status      {status}                         QUEUED/RUNNING/IDLE/DONE/ERROR/STOPPED
    assistant   {text}                           agent prose (Markdown)
    thinking    {text}                           summarized model reasoning (Claude only)
    tool_call   {id, name, input}
    tool_result {id, name, ok, summary, data}
    run         {run_id, status, expression?, metrics, failed, dashboard}
    final       {text, best: {expression, run_id}, usage, simulations_used}
    error       {text}
    done        {status}

Sessions run synchronously in the caller's thread; the server runs them in a
worker thread and fans events out to WebSocket subscribers.
"""
from __future__ import annotations

import itertools
import json
import os
import threading
import time
import uuid
from pathlib import Path

from .backends import StopRequested, make_backend, resolve_backend
from .personas import get_persona
from .tools import DEFAULT_RUNS_DIR, ToolContext

from lucid_alpha.core.paths import AGENT_SESSIONS_DIR as SESSIONS_DIR  # noqa: E402
TERMINAL = {"DONE", "ERROR", "STOPPED"}
LIMITS = {"max_steps": (1, 40), "max_simulations": (0, 50)}


def _clamp(name, value):
    lo, hi = LIMITS[name]
    return max(lo, min(hi, int(value)))


class AgentSession:
    def __init__(self, goal="", persona="researcher", backend="auto", *, max_steps=12,
                 max_simulations=8, dataset="synthetic", seed=11, n_stocks=None,
                 mode="fast_gate", settings=None, context=None, include_private=False,
                 write_artifacts=True, runs_dir=None, panel=None, persist=False,
                 backend_obj=None, session_id=None):
        self.id = session_id or uuid.uuid4().hex[:12]
        self.persona = get_persona(persona)
        self.backend_kind = backend_obj.kind if backend_obj is not None else resolve_backend(backend)
        self.backend = backend_obj or make_backend(self.backend_kind)
        self.goal = goal or ""
        self.context = dict(context or {})
        self.max_steps = _clamp("max_steps", max_steps)
        self.ctx = ToolContext(
            dataset=dataset, seed=int(seed), n_stocks=n_stocks, mode=mode,
            settings={k: v for k, v in (settings or {}).items() if v is not None},
            max_simulations=_clamp("max_simulations", max_simulations),
            include_private=bool(include_private), write_artifacts=write_artifacts,
            runs_dir=str(runs_dir or DEFAULT_RUNS_DIR), panel=panel,
            on_run=self._on_run)
        self.status = "QUEUED"
        self.created_at = time.time()
        self.events = []
        self.messages = []  # Claude conversation history
        self.usage = {"input_tokens": 0, "output_tokens": 0,
                      "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
        self.best = {"expression": None, "run_id": None}
        self.final_text = None
        self._listeners = []
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._seq = itertools.count(1)
        self._calls = itertools.count(1)
        self._persist_path = (SESSIONS_DIR / f"{self.id}.jsonl") if persist else None

    # -- events ------------------------------------------------------------
    def subscribe(self, fn):
        with self._lock:
            self._listeners.append(fn)
            return list(self.events)

    def unsubscribe(self, fn):
        with self._lock:
            if fn in self._listeners:
                self._listeners.remove(fn)

    def emit(self, etype, **data):
        with self._lock:
            ev = {"seq": next(self._seq), "ts": time.time(), "type": etype, **data}
            self.events.append(ev)
            listeners = list(self._listeners)
        if self._persist_path is not None:
            try:
                self._persist_path.parent.mkdir(parents=True, exist_ok=True)
                with open(self._persist_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(ev, default=str) + "\n")
            except OSError:
                pass
        for fn in listeners:
            try:
                fn(ev)
            except Exception:
                pass
        return ev

    def _set_status(self, status):
        self.status = status
        self.emit("status", status=status)

    def _on_run(self, info):
        # The live stream is session-private and carries the expression; the
        # run artifact on disk stays redacted unless include_private is set.
        self.emit("run", **info)

    def next_call_id(self):
        return next(self._calls)

    def add_usage(self, usage):
        if usage is None:
            return
        for k in self.usage:
            self.usage[k] += int(getattr(usage, k, 0) or 0)

    def set_best(self, expression, run_id):
        self.best = {"expression": expression, "run_id": run_id}

    # -- control -----------------------------------------------------------
    def stop(self):
        self._stop.set()

    def check_stop(self):
        if self._stop.is_set():
            raise StopRequested()

    def opening_message(self, goal):
        parts = [goal.strip() or "Use your judgement to make progress for the user."]
        if self.context.get("expression"):
            parts.append(f"Expression in the editor: `{self.context['expression']}`")
        if self.context.get("run_id"):
            parts.append(f"Run to focus on: {self.context['run_id']}")
        st = {k: v for k, v in self.ctx.settings.items()}
        parts.append(
            f"Session limits: {self.ctx.max_simulations} simulations, {self.max_steps} tool "
            f"rounds. Dataset: {self.ctx.dataset} (seed {self.ctx.seed}), mode "
            f"{self.ctx.mode}" + (f", settings {st}" if st else "") + ".")
        return "\n\n".join(parts)

    def _pick_best_from_history(self):
        if self.best.get("run_id") or not self.ctx.history:
            return
        ok = [h for h in self.ctx.history if h["status"] == "PASS"] or self.ctx.history
        h = max(ok, key=lambda r: ((r.get("fitness") or -99), (r.get("sharpe") or -99)))
        self.best = {"expression": h["expression"], "run_id": h["run_id"]}

    def _drive(self, fn, *args):
        self._set_status("RUNNING")
        try:
            text = fn(self, *args)
            self.final_text = text or ""
            self._pick_best_from_history()
            self.emit("final", text=self.final_text, best=self.best, usage=dict(self.usage),
                      simulations_used=self.ctx.simulations_used, backend=self.backend_kind)
            self._set_status("IDLE")
        except StopRequested:
            self._set_status("STOPPED")
        except Exception as exc:
            self.emit("error", text=f"{type(exc).__name__}: {exc}")
            self._set_status("ERROR")
        if self.status in TERMINAL:
            self.emit("done", status=self.status)
        return self

    def run(self, goal=None):
        """Run the opening turn. Returns self; read .final_text / .best / .events."""
        if goal is not None:
            self.goal = goal
        self.emit("session", id=self.id, persona=self.persona.id, backend=self.backend_kind,
                  goal=self.goal, context=self.context,
                  limits={"max_steps": self.max_steps,
                          "max_simulations": self.ctx.max_simulations})
        return self._drive(self.backend.start, self.goal)

    def send(self, text):
        """A follow-up user turn in the same conversation (budget is shared)."""
        if self.status in TERMINAL:
            raise RuntimeError(f"session is {self.status}")
        self._stop.clear()
        self.emit("user", text=text)
        return self._drive(self.backend.follow_up, text)

    def close(self):
        if self.status not in TERMINAL:
            self._set_status("DONE")
            self.emit("done", status="DONE")

    def snapshot(self, with_events=True):
        out = {"session_id": self.id, "persona": self.persona.id, "backend": self.backend_kind,
               "goal": self.goal, "context": self.context, "status": self.status,
               "created_at": self.created_at, "best": self.best,
               "simulations_used": self.ctx.simulations_used,
               "max_simulations": self.ctx.max_simulations, "usage": dict(self.usage),
               "final": self.final_text}
        if with_events:
            out["events"] = list(self.events)
        return out


class SessionManager:
    """In-process registry of agent sessions (one per server process)."""

    def __init__(self, max_concurrent=None):
        self.sessions = {}
        self._lock = threading.Lock()
        limit = int(max_concurrent or os.environ.get("LUCID_AGENT_MAX_CONCURRENT", 2))
        self._slots = threading.BoundedSemaphore(max(1, limit))

    def create(self, **kw):
        s = AgentSession(**kw)
        with self._lock:
            self.sessions[s.id] = s
        return s

    def get(self, sid):
        return self.sessions.get(sid)

    def list(self):
        return sorted(self.sessions.values(), key=lambda s: s.created_at, reverse=True)

    def run_in_thread(self, session, fn, *args):
        """Run session work on a daemon thread, bounded by a concurrency cap."""
        def target():
            with self._slots:
                fn(*args)
        t = threading.Thread(target=target, name=f"agent-{session.id}", daemon=True)
        t.start()
        return t


def run_agent(goal, persona="researcher", backend="auto", **kw):
    """Convenience: run one agent session to completion and return it."""
    return AgentSession(goal, persona, backend, **kw).run()
