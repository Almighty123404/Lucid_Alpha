# Architecture and repository layout

```text
lucid_alpha/                      repository root
├── src/
│   ├── lucid_alpha/              research library (no web/CLI dependencies)
│   │   ├── core/                 config.py (settings, frozen gates), paths.py, settings.py (.env)
│   │   ├── models/               iv_surface.py, risk.py (pure NumPy quant models)
│   │   ├── data/                 data_gen/, real_data.py, providers.py, pit.py, sec_pit.py, fundamentals.py
│   │   ├── engine/               fastexpr/, simulator/, kernels.py
│   │   ├── stats/                selection.py (DSR/PBO/StepM, trial registry), calibration.py
│   │   ├── research/             agents/, competition.py, gp.py
│   │   ├── reporting/            run artifacts, static report, dashboard, compare
│   │   ├── validate.py           end-to-end engine self-checks
│   │   └── cli.py                research competition entry point (`python -m lucid_alpha`)
│   └── fastexp/                  applications over the library
│       ├── cli.py                simulate / batch / compare / audit / agent
│       ├── server.py             Web Studio (FastAPI)
│       ├── sdk.py                notebook SDK
│       ├── agents/               AI agent layer (tools, personas, runtime, API)
│       ├── mcp_server.py         MCP server
│       ├── registry.py           operator / field / template registry
│       └── web/static/           Studio frontend
├── tests/                        pytest suite
├── scripts/                      research and maintenance scripts
├── data/calibration/             calibration schema + records (private files git-ignored)
├── docs/                         guides, risk register, archived research results
├── reports/                      generated outputs (git-ignored)
├── pyproject.toml                package metadata, extras, console scripts, tool config
├── requirements.txt              pinned, reproducible environment (CI, Docker)
├── .env.example                  environment variables
├── Makefile, Dockerfile, .editorconfig
```

## Dependency direction

```text
core  <-  models  <-  data  <-  engine  <->  stats  <-  research  <-  reporting / validate / cli  <-  fastexp
```

Each package imports only from packages to its left. Two lazy, function-level
imports cross between `engine` and `stats` on purpose: `simulator.simulate`
logs every trial to the `stats.selection` registry, and the promotion block in
`stats.selection` reuses `simulator.failed_criteria`. The library never
imports `fastexp`; applications depend on the library.

## Old -> new module paths

| Old (flat) | New |
|---|---|
| `agents.py` | `src/lucid_alpha/research/agents.py` (`lucid_alpha.research.agents`) |
| `calibration.py` | `src/lucid_alpha/stats/calibration.py` (`lucid_alpha.stats.calibration`) |
| `competition.py` | `src/lucid_alpha/research/competition.py` (`lucid_alpha.research.competition`) |
| `config.py` | `src/lucid_alpha/core/config.py` (`lucid_alpha.core.config`) |
| `data_gen.py` | `src/lucid_alpha/data/data_gen.py` (`lucid_alpha.data.data_gen`) |
| `fastexpr.py` | `src/lucid_alpha/engine/fastexpr.py` (`lucid_alpha.engine.fastexpr`) |
| `fundamentals.py` | `src/lucid_alpha/data/fundamentals.py` (`lucid_alpha.data.fundamentals`) |
| `gp.py` | `src/lucid_alpha/research/gp.py` (`lucid_alpha.research.gp`) |
| `iv_surface.py` | `src/lucid_alpha/models/iv_surface.py` (`lucid_alpha.models.iv_surface`) |
| `kernels.py` | `src/lucid_alpha/engine/kernels.py` (`lucid_alpha.engine.kernels`) |
| `pit.py` | `src/lucid_alpha/data/pit.py` (`lucid_alpha.data.pit`) |
| `providers.py` | `src/lucid_alpha/data/providers.py` (`lucid_alpha.data.providers`) |
| `real_data.py` | `src/lucid_alpha/data/real_data.py` (`lucid_alpha.data.real_data`) |
| `reporting.py` | `src/lucid_alpha/reporting.py` (`lucid_alpha.reporting`) |
| `risk.py` | `src/lucid_alpha/models/risk.py` (`lucid_alpha.models.risk`) |
| `sec_pit.py` | `src/lucid_alpha/data/sec_pit.py` (`lucid_alpha.data.sec_pit`) |
| `selection.py` | `src/lucid_alpha/stats/selection.py` (`lucid_alpha.stats.selection`) |
| `simulator.py` | `src/lucid_alpha/engine/simulator.py` (`lucid_alpha.engine.simulator`) |
| `validate.py` | `src/lucid_alpha/validate.py` (`lucid_alpha.validate`) |
| `run.py` | `src/lucid_alpha/cli.py` (`python -m lucid_alpha`, `lucid-alpha`) |
| `fastexp/` | `src/fastexp/` |
| `calibration/` | `data/calibration/` |
| `risk_register.json` | `docs/risk_register.json` |
| `reports/brain_*.json`, `reports/report.md` | `docs/results/` |
| `cache/` | `data/cache/` |

Imports changed from `from simulator import simulate` to
`from lucid_alpha.engine.simulator import simulate`.

## Package internals

The larger modules are packages of focused submodules. Each package's
`__init__` re-exports its public and private names, so imports such as
`from lucid_alpha.engine.simulator import simulate` are unchanged.

**`lucid_alpha.engine.fastexpr`**: FASTEXPR: the alpha expression language (tokenizer, parser, AST rewrites, operator registry and vectorised evaluator).

- `nodes`: AST node types and the language error type.
- `parser`: Tokenizer and recursive-descent parser for expressions and multi-statement programs.
- `rewrite`: AST utilities: serialisation, traversal, field queries and the structural rewrites used by optimizers.
- `primitives`: NumPy numerical kernels behind the operators: cross-sectional ranks/quantiles, rolling windows, group transforms.
- `evaluator`: Evaluation environment, value types, unit checks, the OPERATORS registry and eval_node / eval_program.
- `ops_arithmetic`: Element-wise arithmetic, logical and conditional operators.
- `ops_cross_sectional`: Cross-sectional operators: rank, quantile, zscore, normalize, winsorize, scale, bucket.
- `ops_group`: Group and neutralization operators.
- `ops_vector`: Vector-field reducers (vec_*).
- `ops_timeseries`: Time-series operators (ts_* and friends).
- `ops_transform`: Signal-shaping transforms: trade_when, hump, truncate.

**`lucid_alpha.engine.simulator`**: Backtest simulator: universe and eligibility masks, signal-to-weights portfolio construction, PnL/turnover metrics, BRAIN-style checks and the simulate() entry point.

- `universe`: Settings coercion, signal evaluation and the universe/eligibility masks.
- `portfolio`: Portfolio construction: neutralization, decay, signal-to-weights and delay.
- `metrics`: PnL, Sharpe, turnover, fitness, period/yearly splits and self-correlation.
- `fidelity`: High-fidelity cost/capacity report and the capacity frontier.
- `checks`: Diagnostic BRAIN-style checks (not gates).
- `references`: Reference-alpha pool for the self-correlation gate.
- `core`: simulate(): runs one alpha end to end, applies the frozen gates and logs the trial.

**`lucid_alpha.data.data_gen`**: Synthetic market panel generator: regime/GARCH parameters, the Panel container, provenance checks and generate().

- `params`: Calibrated generator parameters (edges, regimes, GARCH, stress/bear windows, tails).
- `panel`: The Panel container, its fingerprint and provenance validation, and data caveats.
- `kernels`: Small rolling/cross-sectional NumPy helpers used by the generator.
- `generator`: generate() and validate_panel().

**`lucid_alpha.research.agents`**: Rule-based research agents: idea skeletons, economic alignment, dimensional checks, component diagnostics and the Ideator/Optimizer teams.

- `ideas`: The Idea record and expression skeleton/shape helpers.
- `alignment`: Economic-alignment scoring and template family balance.
- `dimensions`: Dimensional (units) analysis of expressions.
- `diagnostics`: Per-component diagnostics and combination justification.
- `teams`: Template banks, the Ideator and Optimizer agents and make_teams().

**`lucid_alpha.reporting`**: Run artifacts: manifests and run ids, series and CSV exports, the HTML report and dashboard, and run comparison.

- `manifest`: Run identity: engine version, expression hash, git state, environment, run ids and the manifest schema.
- `series`: Equity, drawdown, rolling Sharpe and exposure series derived from a simulation.
- `csv_export`: CSV writers for metrics, yearly/period tables, equity, drawdown and exposures.
- `report_html`: The static five-screen HTML report.
- `dashboard`: The interactive HTML dashboard.
- `artifact`: build_run_artifact() (writes reports/runs/<run_id>/), load_summary() and compare_runs().

Operators are registered with `@_register(...)` in the `ops_*` modules of
`lucid_alpha.engine.fastexpr`; `known_operators()` is `sorted(OPERATORS)`. To add
an operator, write a handler `(name, node, env, args, ev)` in the right family
module and decorate it.
