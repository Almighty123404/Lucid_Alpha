# Lucid Alpha Web Studio (the lab website)

Start it with `python -m fastexp.server` and open http://127.0.0.1:8000.
No build step: plain HTML, CSS and JavaScript in `static/`, served by the
FastAPI app in `fastexp/server.py`.

## Pages

| Route | What it shows | Backed by |
|---|---|---|
| `#/studio` | Expression editor (Monaco with autocomplete for every engine operator; plain editor if the CDN is unreachable), server-side parse check, settings, batch upload, pipeline strip, gate ledger, live console | `/api/v1/simulate`, `/batch`, `/batch/upload`, `/ws/logs/{job}`, `/lab/parse` |
| `#/runs`, `#/runs/<id>` | Run catalog; per-run gate ledger, metrics, cumulative PnL, drawdown, exposure, yearly and IS/TEST/OS, risk lens, High-Fidelity block, provenance, artifact audit, file list | `/api/v1/runs`, `/lab/runs/{id}`, `/lab/runs/{id}/series` |
| `#/compare?a=&b=` | Two runs: overlaid PnL, both ledgers, metric deltas | `/lab/compare` |
| `#/agents` | Agent console (personas, goal, live event timeline, follow-ups) and the competition's research teams | `/api/v1/agents/*` (agent layer), `/lab/teams` |
| `#/competition` | Start `run.py N`, leaderboard, rounds with promotion reasons, lessons log, history | `/lab/competition` |
| `#/research` | Start GP campaign or walk-forward, their results, Brain family notes, `reports/report.md` | `/lab/research`, `/lab/research/{script}` |
| `#/selection` | Promotion path and trial registry by scope | `/lab/trials`, `/lab/config` |
| `#/calibration` | Simulator vs real scatter, bias table, turnover law, records | `/lab/calibration` |
| `#/risk` | Model-risk register with filters | `/lab/risk-register` |
| `#/gates` | Cutoffs with provenance, defaults, execution, universes | `/lab/config` |
| `#/data` | Providers, field catalog with PIT flags, vector fields, groups, panel fidelity check | `/lab/data`, `/lab/data/fidelity` |
| `#/operators` | Searchable reference for every operator the engine evaluates | `/api/v1/operators` (names from `fastexpr.known_operators()`, docs from `fastexp/registry.py`) |

Every `/api/v1/lab/*` read endpoint only parses files the engine already
writes; none of them recomputes or changes a gate.

## Extension points

`static/app.js` exposes `window.Lab`:

- `Lab.registerView(name, renderFn)` adds or replaces the `#/name` route.
  `renderFn(route, container)` returns a DOM node (or a promise of one).
- `Lab.on(event, fn)` / `Lab.emit(event, data)`. Events: `route`,
  `job:update`, `job:finished`, `run:finished` (`{run_id, job | agent}`).
- `Lab.askAgent({persona, goal, context: {expression | run_id}})` opens the
  Agents view pre-filled. The Studio, run pages and competition rounds call it
  from their "Ask an agent…" buttons.
- `Lab.api(path, {method, body})`, `Lab.watchJob(jobId)`, `Lab.gateLedger(gates)`,
  `Lab.lineChart(...)`, `Lab.columnChart(...)` for new views.

The Agents view (`static/agents-view.js`) speaks the agent layer's contract:
`GET /api/v1/agents`, `GET /api/v1/agents/tools`, `POST /api/v1/agents/sessions`,
`GET /api/v1/agents/sessions[/{id}]`, `POST .../{id}/message`, `POST .../{id}/stop`
and the WebSocket `/api/v1/ws/agents/{id}`. If those routes are absent it shows
an "agent layer isn't installed" state instead of failing.

## Design

A light "assay bench": cool grey-green bench (`#E6EBE8`) with paper sheets,
ink text (`#17212A`), cobalt (`#1F45C8`) only for things you can act on, and
green, red and ochre reserved for pass, fail and blocked. Type is Schibsted
Grotesk with IBM Plex Mono for expressions only. The signature element is the
gate ledger: each gate is drawn as a measurement on its own scale against its
dashed frozen threshold, not as a pass/fail chip.
