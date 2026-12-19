"""Agent layer: tools, runtime, offline + Claude backends, API, MCP, CLI.

No network and no API key: the Claude backend runs against a scripted fake
client that returns SDK-shaped objects; everything else uses the small
session panel and temp artifact roots.
"""
import copy
import json
import time
from types import SimpleNamespace as NS

import pytest

from lucid_alpha.core import config
from fastexp.agents import AgentSession, ToolContext, call_tool, run_agent
from fastexp.agents import tools as T
from fastexp.agents.backends import ClaudeBackend, extract_expressions
from fastexp.agents.personas import PERSONAS
from fastexp.mcp_server import MCPServer

pytestmark = pytest.mark.filterwarnings(
    "ignore:Using `httpx` with `starlette.testclient` is deprecated")

GOOD = "-ts_zscore(returns, 5)"


@pytest.fixture
def ctx(panel, tmp_path):
    return ToolContext(panel=panel, runs_dir=str(tmp_path / "runs"), max_simulations=4)


# --------------------------------------------------------------------------
# tools
# --------------------------------------------------------------------------
def test_validate_expression(ctx):
    ok, r = call_tool(ctx, "validate_expression", {"expression": "rank(close)"})
    assert ok and r["valid"] and r["fields"] == ["close"] and r["skeleton"] == "rank(F)"
    ok, r = call_tool(ctx, "validate_expression", {"expression": "rank(close"})
    assert ok and not r["valid"] and r["error"]
    ok, r = call_tool(ctx, "validate_expression", {"expression": "rank(not_a_field)"})
    assert ok and not r["valid"] and "not_a_field" in r["error"]
    ok, r = call_tool(ctx, "validate_expression", {"expression": "rank(close + volume)"})
    assert r["dimension_warnings"]


def test_tool_input_checks(ctx):
    assert call_tool(ctx, "nope", {}) == (False, {"error": "unknown tool 'nope'"})
    ok, r = call_tool(ctx, "validate_expression", {})
    assert not ok and "missing" in r["error"]
    ok, r = call_tool(ctx, "validate_expression", {"expression": "rank(close)", "x": 1})
    assert not ok and "unexpected" in r["error"]
    ok, r = call_tool(ctx, "simulate_alpha", {"expression": GOOD, "universe": "TOP9"})
    assert not ok and "universe" in r["error"]
    assert ctx.simulations_used == 0


def test_simulate_writes_artifact_and_respects_budget(ctx):
    seen = []
    ctx.on_run = seen.append
    ok, r = call_tool(ctx, "simulate_alpha", {"expression": GOOD})
    assert ok and r["status"] in ("PASS", "FAIL") and "sharpe" in r["metrics"]
    assert set(r["gates"]) >= {"sharpe", "fitness", "turnover"}
    assert (T.Path(ctx.runs_dir) / r["run_id"] / "dashboard.html").exists()
    # privacy: public artifact is redacted by default
    prov = json.loads((T.Path(ctx.runs_dir) / r["run_id"] / "provenance.json").read_text())
    assert prov["expression"] is None
    assert seen and seen[0]["run_id"] == r["run_id"]
    ctx.max_simulations = 1
    ok, r2 = call_tool(ctx, "simulate_alpha", {"expression": "rank(close)"})
    assert not ok and "budget" in r2["error"]


def test_same_expression_twice_gets_unique_run_ids(ctx):
    _, a = call_tool(ctx, "simulate_alpha", {"expression": GOOD})
    _, b = call_tool(ctx, "simulate_alpha", {"expression": GOOD})
    assert a["run_id"] != b["run_id"]


def test_runs_fixes_promotion(ctx):
    _, a = call_tool(ctx, "simulate_alpha", {"expression": GOOD})
    ok, fx = call_tool(ctx, "suggest_fixes", {"run_id": a["run_id"]})
    assert ok and isinstance(fx["fixes"], list)
    assert all(f["expression"] != GOOD for f in fx["fixes"])
    _, b = call_tool(ctx, "simulate_alpha", {"expression": "rank(close)"})
    ok, runs = call_tool(ctx, "list_runs", {"limit": 5})
    assert ok and {a["run_id"], b["run_id"]} <= {r["run_id"] for r in runs["runs"]}
    ok, g = call_tool(ctx, "get_run", {"run_id": a["run_id"]})
    assert ok and g["expression"] == GOOD
    ok, c = call_tool(ctx, "compare_runs", {"run_id_a": a["run_id"], "run_id_b": b["run_id"]})
    assert ok and c["metrics"][0]["metric"] == "sharpe"
    ok, p = call_tool(ctx, "check_promotion", {"run_id": a["run_id"]})
    assert ok and isinstance(p["eligible"], bool)
    ok, e = call_tool(ctx, "get_run", {"run_id": "../../etc"})
    assert not ok


def test_tools_never_touch_gates(ctx):
    before = (copy.deepcopy(config.GATE_INVARIANTS), copy.deepcopy(config.CUTOFFS))
    ok, th = call_tool(ctx, "get_gate_thresholds", {})
    th["gates"]["sharpe_min"] = 0.0  # mutating the result must not leak back
    call_tool(ctx, "simulate_alpha", {"expression": GOOD})
    assert (config.GATE_INVARIANTS, config.CUTOFFS) == before
    assert not any("threshold" in t.name and t.name != "get_gate_thresholds" for t in T.TOOLS)


def test_simulations_are_logged_trials(ctx):
    from lucid_alpha.stats import selection
    n0 = selection.TrialRegistry().count(None, None)
    call_tool(ctx, "simulate_alpha", {"expression": GOOD})
    assert selection.TrialRegistry().count(None, None) == n0 + 1


def test_tool_specs_are_valid_schemas():
    for t in T.TOOLS:
        s = t.spec()
        assert s["input_schema"]["type"] == "object"
        assert set(s["input_schema"]["required"]) <= set(s["input_schema"]["properties"])
    for p in PERSONAS.values():
        assert set(p.tools) <= set(T.TOOLS_BY_NAME)
    assert "simulate_alpha" not in PERSONAS["copilot"].tools


def test_extract_expressions():
    assert extract_expressions("fix `-ts_zscore(returns, 5)` please") == ["-ts_zscore(returns, 5)"]
    got = extract_expressions("make rank(ts_delta(ebitda, 63)) / assets pass")
    assert got[0] == "rank(ts_delta(ebitda, 63)) / assets"
    assert extract_expressions("no expression here") == []


# --------------------------------------------------------------------------
# offline backend
# --------------------------------------------------------------------------
@pytest.mark.parametrize("persona,goal", [
    ("researcher", "quality alpha with ebitda and leverage"),
    ("optimizer", f"fix the turnover of `{GOOD}`"),
    ("copilot", "which operators reduce turnover? what are the gates?"),
])
def test_offline_personas(panel, tmp_path, persona, goal):
    s = run_agent(goal, persona, "offline", panel=panel, runs_dir=str(tmp_path),
                  max_simulations=3)
    types = [e["type"] for e in s.events]
    assert s.status == "IDLE", [e for e in s.events if e["type"] == "error"]
    assert types[0] == "session" and "final" in types
    assert s.ctx.simulations_used <= 3
    assert [e["seq"] for e in s.events] == sorted(e["seq"] for e in s.events)
    if persona == "copilot":
        assert s.ctx.simulations_used == 0 and "sharpe_min" in s.final_text
    else:
        assert s.best["run_id"] and "run" in types


def test_offline_auditor_and_followup(panel, tmp_path):
    s = AgentSession(f"fix `{GOOD}`", "optimizer", "offline", panel=panel,
                     runs_dir=str(tmp_path), max_simulations=2)
    s.run()
    rid = s.best["run_id"]
    a = run_agent("", "auditor", "offline", panel=panel, runs_dir=str(tmp_path),
                  context={"run_id": rid})
    assert a.status == "IDLE" and rid in a.final_text
    assert any(w in a.final_text for w in ("PROMOTE", "HOLD", "REJECT"))
    s.send("now try `rank(close)`")  # budget exhausted: reports it, no crash
    assert s.status == "IDLE" and "budget" in s.final_text.lower()
    s.close()
    assert s.status == "DONE" and s.events[-1]["type"] == "done"
    with pytest.raises(RuntimeError):
        s.send("again")


def test_stop_request(panel, tmp_path):
    s = AgentSession("quality", "researcher", "offline", panel=panel, runs_dir=str(tmp_path))
    s.stop()
    s.run()
    assert s.status == "STOPPED" and s.events[-1] == {**s.events[-1], "type": "done"}


# --------------------------------------------------------------------------
# Claude backend (scripted fake client, SDK-shaped responses)
# --------------------------------------------------------------------------
class FakeMessages:
    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def create(self, **kw):
        kw = dict(kw)
        kw["messages"] = list(kw["messages"])  # snapshot: the session keeps appending
        self.calls.append(kw)
        return self.script.pop(0)


def _resp(blocks, stop):
    return NS(content=blocks, stop_reason=stop,
              usage=NS(input_tokens=100, output_tokens=20, cache_read_input_tokens=50,
                       cache_creation_input_tokens=0))


def _tool(i, name, inp):
    return NS(type="tool_use", id=i, name=name, input=inp)


def _text(t):
    return NS(type="text", text=t)


def _fake_client(script):
    msgs = FakeMessages(script)
    return NS(beta=NS(messages=msgs)), msgs


def test_claude_backend_tool_loop(panel, tmp_path):
    client, msgs = _fake_client([
        _resp([NS(type="thinking", thinking="plan: validate then simulate"),
               _text("Testing reversal."), _tool("t1", "validate_expression", {"expression": GOOD})],
              "tool_use"),
        _resp([_tool("t2", "simulate_alpha", {"expression": GOOD}),
               _tool("t3", "get_gate_thresholds", {})], "tool_use"),
        _resp([_text("**Done.** Best run reported.")], "end_turn"),
    ])
    s = AgentSession("test reversal", "researcher", backend_obj=ClaudeBackend(client=client),
                     panel=panel, runs_dir=str(tmp_path), max_simulations=2)
    s.run()
    assert s.status == "IDLE" and s.final_text == "**Done.** Best run reported."
    kw = msgs.calls[0]
    assert kw["model"] == "claude-opus-5-5" and kw["thinking"]["type"] == "adaptive"
    assert kw["fallbacks"] == "default" and kw["betas"] == ["server-side-fallback-2026-07-01"]
    assert {t["name"] for t in kw["tools"]} == set(PERSONAS["researcher"].tools)
    # parallel tool results come back in ONE user message, matched by id
    last = msgs.calls[2]["messages"][-1]
    assert last["role"] == "user" and [b["tool_use_id"] for b in last["content"]] == ["t2", "t3"]
    types = [e["type"] for e in s.events]
    assert "thinking" in types and "run" in types
    assert s.best["run_id"] and s.usage["input_tokens"] == 300


def test_claude_backend_persona_tool_guard(panel, tmp_path):
    client, msgs = _fake_client([
        _resp([_tool("x", "simulate_alpha", {"expression": GOOD})], "tool_use"),
        _resp([_text("ok")], "end_turn"),
    ])
    s = AgentSession("q", "copilot", backend_obj=ClaudeBackend(client=client),
                     panel=panel, runs_dir=str(tmp_path))
    s.run()
    res = msgs.calls[1]["messages"][-1]["content"][0]
    assert res["is_error"] is True and "not available" in res["content"]
    assert s.ctx.simulations_used == 0


def test_claude_backend_step_limit(panel, tmp_path):
    loop = [_resp([_tool(f"v{i}", "list_operators", {"query": "rank"})], "tool_use") for i in range(2)]
    client, msgs = _fake_client(loop + [_resp([_text("final report")], "end_turn")])
    s = AgentSession("q", "copilot", backend_obj=ClaudeBackend(client=client),
                     panel=panel, runs_dir=str(tmp_path), max_steps=2)
    s.run()
    assert s.final_text == "final report" and msgs.calls[-1]["tool_choice"] == {"type": "none"}


def test_claude_backend_refusal_is_error(panel, tmp_path):
    client, _ = _fake_client([_resp([], "refusal")])
    s = AgentSession("q", "copilot", backend_obj=ClaudeBackend(client=client),
                     panel=panel, runs_dir=str(tmp_path))
    s.run()
    assert s.status == "ERROR" and any(e["type"] == "error" for e in s.events)


# --------------------------------------------------------------------------
# HTTP + WebSocket API
# --------------------------------------------------------------------------
@pytest.fixture
def client(panel, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from fastexp.agents import api
    from fastexp.server import app
    monkeypatch.setattr(T, "build_panel", lambda *a, **k: panel)
    monkeypatch.setattr(api, "RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setattr("fastexp.agents.runtime.SESSIONS_DIR", tmp_path / "sessions")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    return TestClient(app)


def _wait(client, sid, statuses=("IDLE", "ERROR", "STOPPED", "DONE"), timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        d = client.get(f"/api/v1/agents/sessions/{sid}").json()
        if d["status"] in statuses:
            return d
        time.sleep(0.1)
    raise AssertionError("session did not finish")


def test_api_info_and_tools(client):
    info = client.get("/api/v1/agents").json()
    assert {p["id"] for p in info["personas"]} == set(PERSONAS)
    assert info["backends"]["offline"]["available"] is True
    names = {t["name"] for t in client.get("/api/v1/agents/tools").json()["tools"]}
    assert {"simulate_alpha", "validate_expression", "check_promotion"} <= names
    assert client.get("/agents").status_code == 200


def test_api_validation(client):
    assert client.post("/api/v1/agents/sessions", json={"goal": "x", "persona": "zz"}).status_code == 422
    assert client.post("/api/v1/agents/sessions", json={"goal": ""}).status_code == 422
    assert client.post("/api/v1/agents/sessions",
                       json={"goal": "x", "max_simulations": 999}).status_code == 422
    assert client.get("/api/v1/agents/sessions/nope").status_code == 404


def test_api_session_lifecycle_and_ws(client):
    r = client.post("/api/v1/agents/sessions", json={
        "goal": "", "persona": "optimizer", "backend": "offline", "max_simulations": 2,
        "context": {"expression": GOOD}}).json()
    sid = r["session_id"]
    d = _wait(client, sid)
    assert d["status"] == "IDLE" and d["best"]["run_id"] and d["simulations_used"] <= 2
    with client.websocket_connect(f"/api/v1/ws/agents/{sid}") as ws:
        first = json.loads(ws.receive_text())
        assert first["type"] == "session"
    assert any(s["session_id"] == sid for s in client.get("/api/v1/agents/sessions").json()["sessions"])
    assert client.post(f"/api/v1/agents/sessions/{sid}/message", json={"text": "and `rank(close)`"}).status_code == 200
    _wait(client, sid)
    assert client.post(f"/api/v1/agents/sessions/{sid}/stop").json()["status"] == "DONE"
    assert client.post(f"/api/v1/agents/sessions/{sid}/message", json={"text": "x"}).status_code == 409


# --------------------------------------------------------------------------
# MCP + CLI + SDK
# --------------------------------------------------------------------------
def test_mcp_server(ctx):
    srv = MCPServer(ctx)
    init = srv.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                       "params": {"protocolVersion": "2025-06-18"}})
    assert init["result"]["protocolVersion"] == "2025-06-18"
    assert srv.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    tools = srv.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})["result"]["tools"]
    assert {t["name"] for t in tools} == set(T.TOOLS_BY_NAME)
    res = srv.handle({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                      "params": {"name": "validate_expression", "arguments": {"expression": "rank(close)"}}})
    assert res["result"]["isError"] is False and res["result"]["structuredContent"]["valid"]
    bad = srv.handle({"jsonrpc": "2.0", "id": 4, "method": "tools/call",
                      "params": {"name": "simulate_alpha", "arguments": {}}})
    assert bad["result"]["isError"] is True
    assert srv.handle({"jsonrpc": "2.0", "id": 5, "method": "x"})["error"]["code"] == -32601


def test_cli_agent(panel, tmp_path, monkeypatch, capsys):
    from fastexp import cli
    monkeypatch.setattr(T, "build_panel", lambda *a, **k: panel)
    cli.main(["agent", "--persona", "optimizer", "--backend", "offline", "--expr", GOOD,
              "--max-simulations", "2", "--output", str(tmp_path)])
    out = capsys.readouterr().out
    assert "STATUS   : DONE" in out and "simulate_alpha" in out


def test_sdk_agent(panel, tmp_path):
    import fastexp as fe
    s = fe.agent(f"fix `{GOOD}`", persona="optimizer", backend="offline", panel=panel,
                 out_root=str(tmp_path), max_simulations=1, verbose=False)
    assert s.best["run_id"] and s.best_run().run_id == s.best["run_id"]
