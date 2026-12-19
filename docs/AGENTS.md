# AI Agents in Lucid Alpha

Lucid Alpha ships an agent layer that lets an AI agent drive the research
pipeline end to end: write and validate expressions, backtest them, read the
gate results, fix what fails, and check promotion. The same tools power four
surfaces: the Web Studio, the CLI, the Python SDK and an MCP server for
external agents such as Claude Code.

```text
             Web Studio (/agents)   CLI (fastexp agent)   SDK (fe.agent)   MCP clients
                        \                 |                  /                |
                         AgentSession (persona + backend + budget + event log)  |
                                         |                                     |
                              src/fastexp/agents/tools.py  <-----------------------+
                                         |
        lucid_alpha.engine (fastexpr · simulator.simulate) · gates · TrialRegistry · run artifacts
```

## Backends

| Backend | When it runs | What it does |
|---|---|---|
| `anthropic` | Anthropic credentials present | Claude (`claude-opus-5-5` by default) plans and calls the tools in a tool-use loop, with adaptive thinking, prompt caching and server-side refusal fallback. |
| `offline` | Always available | A deterministic planner per persona built on the repository's own Ideator templates and rule-based Optimizer. No network, no key. Used in CI. |
| `auto` (default) | | `anthropic` if credentials are present, otherwise `offline`. |

Credentials for the Claude backend: run `ant auth login` (browser sign-in to a
Claude Console account), or set `ANTHROPIC_API_KEY`. Optional environment
variables:

- `LUCID_AGENT_MODEL` (default `claude-opus-5-5`)
- `LUCID_AGENT_EFFORT` (default `high`; one of `low`, `medium`, `high`, `xhigh`, `max`)
- `LUCID_AGENT_MAX_CONCURRENT` (default `2` sessions running at once per server)

## Personas

| Persona | Role | Can simulate |
|---|---|---|
| `researcher` | Turns a hypothesis into candidate expressions, backtests them and iterates on the best near-miss. | yes |
| `optimizer` | Takes one expression (or run) and works through its failing gates one change at a time. | yes |
| `auditor` | Reviews a run for fragility and promotion readiness; verdict promote / hold / reject. | only for robustness checks |
| `copilot` | Answers questions about operators, fields, gates and runs. | no |

A persona only receives the tools on its allow-list; a call outside it is
returned to the agent as an error and never runs.

## Tools

| Tool | Cost | Purpose |
|---|---|---|
| `validate_expression` | free | Parse, unknown-field check, AST size, dimensional warnings, duplicate-skeleton detection. |
| `simulate_alpha` | 1 simulation | Full pipeline backtest; writes a run artifact; returns metrics, every gate, yearly Sharpe, DSR and expected-real metrics. |
| `diagnose_components` | 1 per leg | Standalone keep/drop verdict per leg of `a+b`, `a-b`, `a*b`. |
| `suggest_fixes` | free for a session run, else 1 | Rule-based optimizer rewrites targeted at the failing gates. |
| `check_promotion` | free | Promotion block: gates + Deflated Sharpe with logged trial count + expected-real check. |
| `list_runs`, `get_run`, `compare_runs` | free | Read run artifacts. |
| `list_operators`, `list_fields`, `list_templates`, `get_gate_thresholds` | free | Reference data (gates are read-only). |

## Guardrails

- **Gate invariance.** No tool can change thresholds, overrides or config.
  `get_gate_thresholds` is read-only and a test asserts the config is unchanged
  after agent activity.
- **Honest multiplicity.** Every agent simulation goes through
  `simulator.simulate`, which logs it to the TrialRegistry. Agent exploration
  therefore raises N_trials and deflates the Sharpe of later candidates,
  exactly like manual runs.
- **Budgets.** Each session has a simulation budget (default 8, max 50) and a
  tool-round cap (default 12, max 40). When the round cap is hit the agent must
  write its report without further tool calls.
- **Privacy.** Run artifacts are written with `include_private=False` unless
  the session asks otherwise, so public artifacts carry only the expression
  hash. The live event stream and the session transcript
  (`reports/agent_sessions/<id>.jsonl`, git-ignored) contain expressions and
  are local to your machine.
- **Unique artifacts.** Run directories are claimed atomically; the same
  expression simulated twice in one second gets a `_2` suffix instead of
  overwriting the first artifact.
- **Stop button.** A stop request takes effect before the next tool call.

## Web Studio

Start the server (`python -m fastexp.server`) and open
<http://127.0.0.1:8000/agents> for the reference Agents panel. Deep links let
other pages hand work to an agent:

```text
/agents?persona=optimizer&expr=-ts_zscore(returns,%205)&autostart=1
/agents?persona=auditor&run_id=<run_id>&autostart=1
```

### HTTP API

| Method | Path | Body / result |
|---|---|---|
| GET | `/api/v1/agents` | backends (with availability), default backend, personas, limits |
| GET | `/api/v1/agents/tools` | tool specs: `name`, `description`, `input_schema` |
| POST | `/api/v1/agents/sessions` | `{goal, persona, backend, max_steps, max_simulations, dataset, seed, mode, universe, neutralization, truncation, decay, include_private, context:{expression?, run_id?}}` -> `{session_id, status, backend, persona}` |
| GET | `/api/v1/agents/sessions` | session summaries |
| GET | `/api/v1/agents/sessions/{id}` | status, best `{expression, run_id}`, usage, full event log |
| POST | `/api/v1/agents/sessions/{id}/message` | `{text}`: follow-up turn (session must be `IDLE`) |
| POST | `/api/v1/agents/sessions/{id}/stop` | stop a running turn, or close an idle session |
| WS | `/api/v1/ws/agents/{id}` | replays the event log, then streams live events |

Session statuses: `QUEUED`, `RUNNING`, `IDLE` (turn finished, follow-ups
allowed), `DONE`, `ERROR`, `STOPPED`.

### Events

Every event has `seq`, `ts` and `type`:

| type | fields |
|---|---|
| `session` | `id, persona, backend, goal, context, limits` |
| `status` | `status` |
| `user` | `text` (follow-up) |
| `assistant` | `text` (Markdown) |
| `thinking` | `text` (summarized reasoning, Claude backend only) |
| `tool_call` | `id, name, input` |
| `tool_result` | `id, name, ok, summary, data` |
| `run` | `run_id, status, expression, metrics, failed, dashboard` |
| `final` | `text, best, usage, simulations_used, backend` |
| `error` | `text` |
| `done` | `status` (terminal) |

## CLI

```bash
python -m fastexp.cli agent --goal "Find a quality alpha using EBITDA and leverage"
python -m fastexp.cli agent --persona optimizer --expr "-ts_zscore(returns, 5)" --max-simulations 6
python -m fastexp.cli agent --persona auditor --run-id <run_id>
python -m fastexp.cli agent --persona copilot --goal "Which operators reduce turnover?" --backend offline
python -m fastexp.cli agent ... --json             # full session (events included) as JSON
```

## Python SDK

```python
import fastexp as fe

s = fe.agent("Test whether short-term reversal works better with volume conditioning")
print(s.final_text)
run = s.best_run()          # fastexp.Run for the best artifact, or None
run.show_dashboard()
```

For finer control use `fastexp.agents.AgentSession` directly: `subscribe(fn)`
to receive events, `run()`, `send(text)` for follow-ups, `stop()`, `close()`.

## MCP server (Claude Code, Claude Desktop, other agents)

```bash
python -m fastexp.mcp_server --max-simulations 20
```

Claude Code: `claude mcp add lucid-alpha -- python -m fastexp.mcp_server`
(run it from the repository root).

Claude Desktop (`claude_desktop_config.json`):

```json
{"mcpServers": {"lucid-alpha": {"command": "python",
  "args": ["-m", "fastexp.mcp_server"], "cwd": "/path/to/lucid_alpha"}}}
```

The server speaks MCP over stdio (JSON-RPC 2.0, newline-delimited) with no
extra dependency, and exposes the same twelve tools. The simulation budget
applies per server process.

## Extending

- **New tool:** write `t_<name>(ctx, args)` in `src/fastexp/agents/tools.py`,
  register a `Tool(...)` with a JSON schema in `TOOLS`, add a summary branch in
  `summarize_result`, and add it to the personas that should use it.
- **New persona:** add a `Persona` in `src/fastexp/agents/personas.py` and an
  offline playbook method `_<id>` on `OfflineBackend`.
