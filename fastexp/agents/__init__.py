"""Lucid Alpha agent layer.

Agents (Claude via the Anthropic API, or a deterministic offline planner) drive
the research pipeline through typed tools:

    from fastexp.agents import run_agent
    s = run_agent("Find a quality alpha that passes all gates", persona="researcher")
    print(s.final_text, s.best)

Surfaces: Web Studio API (`fastexp.agents.api`), CLI (`python -m fastexp.cli agent`),
SDK (`fastexp.agent(...)`), and an MCP server (`python -m fastexp.mcp_server`) so
external agents such as Claude Code or Claude Desktop can use the same tools.
"""
from .personas import PERSONAS, get_persona
from .runtime import AgentSession, SessionManager, run_agent
from .tools import TOOLS, ToolContext, call_tool, tool_specs

__all__ = ["PERSONAS", "get_persona", "AgentSession", "SessionManager", "run_agent",
           "TOOLS", "ToolContext", "call_tool", "tool_specs"]
