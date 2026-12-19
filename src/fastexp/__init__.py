"""Fastexp package root (artifact-first research platform).

CLI:    `python -m fastexp.cli simulate ...`
Server: `python -m fastexp.server`
SDK:    `import fastexp as fe; fe.simulate(...)`, `fe.agent(goal)`
Agents: `python -m fastexp.cli agent --goal ...`, MCP: `python -m fastexp.mcp_server`

The simulation engine modules live at the repository root and are imported as
top-level modules; this package hosts the user-facing CLI, Web Studio server,
and the notebook SDK. SDK access is lazy so that `import fastexp` stays cheap
(the CLI and server must not pay for pandas/IPython import cost).
"""
__version__ = "1.0.0"

__all__ = ["simulate", "batch", "Run", "agent"]


def __getattr__(name):
    if name in ("simulate", "batch", "Run", "agent"):
        from . import sdk
        return getattr(sdk, name)
    raise AttributeError(f"module 'fastexp' has no attribute {name!r}")
