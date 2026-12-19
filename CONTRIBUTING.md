# Contributing

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\\Scripts\\Activate.ps1
make install            # or: pip install -r requirements.txt && pip install -e . --no-deps
cp .env.example .env    # optional: Claude credentials for the agent layer
make test
```

## Where code goes

| Change | Package |
|---|---|
| Settings, gates, paths | `src/lucid_alpha/core/` |
| IV surface and risk models | `src/lucid_alpha/models/` |
| Data generators, providers, point-in-time store | `src/lucid_alpha/data/` |
| Operators, evaluator, simulation pipeline, kernels | `src/lucid_alpha/engine/` |
| DSR/PBO/StepM, trial registry, calibration | `src/lucid_alpha/stats/` |
| Research teams, competition, GP | `src/lucid_alpha/research/` |
| Artifacts, reports, dashboards | `src/lucid_alpha/reporting.py` |
| CLI, Web Studio, SDK, agents, MCP | `src/fastexp/` |
| One-off research and maintenance scripts | `scripts/` |

Dependency direction: `core` <- `models` <- `data` <- `engine` <-> `stats` <- `research`
<- `reporting` <- `fastexp` (see docs/ARCHITECTURE.md). Library code never imports from `fastexp`.

## Rules

- Gate invariance: thresholds in `core/config.py` are pinned by
  `tests/test_gates_invariant.py`. Tightening is allowed; loosening is a defect.
- Every simulation is a logged trial; never bypass `simulator.simulate` for
  candidate evaluation.
- Add or update tests with every behaviour change; `make test` must pass.
- Do not commit `.env`, `reports/`, `data/cache/` or private calibration files.
