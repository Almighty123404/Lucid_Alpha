"""Lucid Alpha MCP server: the agent tools over the Model Context Protocol (stdio).

Lets any MCP client (Claude Code, Claude Desktop, other agent frameworks) drive
the research pipeline with the same tools the built-in agents use: validate,
simulate, diagnose, suggest fixes, check promotion, read runs.

    python -m fastexp.mcp_server [--max-simulations 20] [--seed 11] [--dataset synthetic]

Claude Code:   claude mcp add lucid-alpha -- python -m fastexp.mcp_server
Claude Desktop (claude_desktop_config.json):
    {"mcpServers": {"lucid-alpha": {"command": "python",
                                    "args": ["-m", "fastexp.mcp_server"],
                                    "cwd": "/path/to/lucid_alpha"}}}

Dependency-free: implements the stdio transport (newline-delimited JSON-RPC 2.0)
for initialize, ping, tools/list and tools/call. Logs go to stderr only; stdout
carries protocol messages. The simulation budget applies per server process,
and every simulation is logged as a trial exactly like a Studio run.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import sys

from fastexp import __version__
from fastexp.agents.tools import TOOLS, ToolContext, call_tool

SUPPORTED_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
INSTRUCTIONS = (
    "Lucid Alpha research pipeline. Gates are frozen; improve the alpha, never the bar. "
    "validate_expression is free, simulate_alpha consumes budget and is logged as a trial "
    "(it deflates Sharpe for later trials). Results are synthetic and optimistic: report "
    "DSR and expected-real metrics alongside raw Sharpe.")


class MCPServer:
    def __init__(self, ctx: ToolContext):
        self.ctx = ctx

    def handle(self, msg):
        """Return a response dict, or None for notifications."""
        mid = msg.get("id")
        method = msg.get("method")
        params = msg.get("params") or {}
        if mid is None:  # notification (e.g. notifications/initialized)
            return None
        try:
            if method == "initialize":
                ver = params.get("protocolVersion")
                return self._ok(mid, {
                    "protocolVersion": ver if ver in SUPPORTED_VERSIONS else SUPPORTED_VERSIONS[1],
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "lucid-alpha", "version": __version__},
                    "instructions": INSTRUCTIONS,
                })
            if method == "ping":
                return self._ok(mid, {})
            if method == "tools/list":
                return self._ok(mid, {"tools": [
                    {"name": t.name, "description": t.description, "inputSchema": t.input_schema}
                    for t in TOOLS]})
            if method == "tools/call":
                name = params.get("name")
                # Engine code may print; stdout belongs to the protocol.
                with contextlib.redirect_stdout(sys.stderr):
                    ok, result = call_tool(self.ctx, name, params.get("arguments") or {})
                if not ok and str(result.get("error", "")).startswith("unknown tool"):
                    return self._error(mid, -32602, result["error"])
                return self._ok(mid, {
                    "content": [{"type": "text", "text": json.dumps(result, default=str)}],
                    "structuredContent": result,
                    "isError": not ok,
                })
            return self._error(mid, -32601, f"method not found: {method}")
        except Exception as exc:  # never crash the transport
            return self._error(mid, -32603, f"{type(exc).__name__}: {exc}")

    @staticmethod
    def _ok(mid, result):
        return {"jsonrpc": "2.0", "id": mid, "result": result}

    @staticmethod
    def _error(mid, code, message):
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": code, "message": message}}

    def serve(self, stdin=sys.stdin, stdout=sys.stdout):
        for line in stdin:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except ValueError:
                resp = self._error(None, -32700, "parse error")
            else:
                if isinstance(msg, list):  # JSON-RPC batch
                    resp = [r for r in (self.handle(m) for m in msg) if r is not None] or None
                else:
                    resp = self.handle(msg)
            if resp is not None:
                stdout.write(json.dumps(resp, default=str) + "\n")
                stdout.flush()


def main(argv=None):
    from lucid_alpha.core.settings import load_env
    load_env()
    ap = argparse.ArgumentParser(prog="fastexp.mcp_server")
    ap.add_argument("--dataset", default="synthetic", choices=["synthetic", "real"])
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--mode", default="fast_gate", choices=["fast_gate", "high_fidelity"])
    ap.add_argument("--max-simulations", type=int, default=20)
    ap.add_argument("--output", default=None, help="run artifact root (default reports/runs)")
    ap.add_argument("--include-private", action="store_true")
    ns = ap.parse_args(argv)
    kw = {"runs_dir": ns.output} if ns.output else {}
    ctx = ToolContext(dataset=ns.dataset, seed=ns.seed, mode=ns.mode,
                      max_simulations=ns.max_simulations,
                      include_private=ns.include_private, **kw)
    print(f"lucid-alpha MCP server ready ({len(TOOLS)} tools)", file=sys.stderr)
    MCPServer(ctx).serve()


if __name__ == "__main__":
    main()
