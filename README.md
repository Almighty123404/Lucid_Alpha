<p align="center">
  <img src="docs/readme/banner.svg" width="100%" alt="Lucid Alpha: a reproducible, artifact-first lab for alpha expressions">
</p>

<div align="center">

[![CI](https://github.com/Almighty123404/Lucid_Alpha/actions/workflows/ci.yml/badge.svg)](https://github.com/Almighty123404/Lucid_Alpha/actions/workflows/ci.yml) <img src="https://img.shields.io/badge/Python-3.13-0E7A3E?style=flat-square&labelColor=050A07&logo=python&logoColor=white" alt="Python 3.13"> <img src="https://img.shields.io/badge/Tests-212%20passing-14A35A?style=flat-square&labelColor=050A07&logo=pytest&logoColor=white" alt="212 tests passing"> <img src="https://img.shields.io/badge/Gates-frozen%20%26%20versioned-0B6E4F?style=flat-square&labelColor=050A07" alt="Gates frozen and versioned"> <img src="https://img.shields.io/badge/Artifacts-hashed%20%26%20auditable-0E6E8C?style=flat-square&labelColor=050A07" alt="Artifacts hashed and auditable"> <img src="https://img.shields.io/badge/License-MIT-1F4D3A?style=flat-square&labelColor=050A07" alt="MIT License">

🚀 [**Quick start**](#-6-quickstart) · 🧠 [**How it works**](#-4-architecture) · 📈 [**Results**](#-5-what-a-run-looks-like) · 💻 [**Web Studio**](#-11-web-studio--python-sdk) · 🤖 [**Agents**](#-12-ai-agents) · 📚 [**References**](#-23-references)

<br>

<img src="docs/readme/tagline.svg" width="88%" alt="Write an alpha, simulate it, gate it, and promote it only with lineage and a Deflated Sharpe that survives the trial count">

</div>

<br>

<table>
<tr>
<td align="center" width="25%"><h2>212</h2>tests, all passing on Python 3.13</td>
<td align="center" width="25%"><h2>70</h2>operators in the expression language, over 26 panel fields</td>
<td align="center" width="25%"><h2>6</h2>frozen promotion gates that tests stop anyone loosening</td>
<td align="center" width="25%"><h2>1</h2>run folder per simulation, identical from Studio, CLI, SDK or agents</td>
</tr>
</table>

## 💡 In one paragraph each

<table>
<tr>
<td width="33%" valign="top">

**💡 The problem**<br>
Alpha research is a search over thousands of formulas. Test enough of them and some will look brilliant by luck; change a threshold, peek at the future by a day, or forget how many you tried, and a backtest stops meaning anything.

</td>
<td width="33%" valign="top">

**🎯 Our solution**<br>
A lab that turns one expression into a fully recorded run: a small language for the formula, a seeded market panel, a fixed ten-step simulator, six frozen gates, and statistics that count every trial before anything is promoted.

</td>
<td width="33%" valign="top">

**🔑 The key insight**<br>
Make honesty structural, not a habit. Gates live in one versioned file guarded by a test, every simulation is logged to a registry, and the Deflated Sharpe uses that count, so the more you search, the higher the bar.

</td>
</tr>
</table>

> **Research and simulation only.** Lucid Alpha is not a trading system, a brokerage integration, investment advice, or an official WorldQuant Brain implementation. Backtest results are not forecasts.

## 📊 Project at a glance

<p align="center">
  <img src="docs/readme/card-stats.svg" width="49%" alt="Project at a glance: 17,400 lines of Python, 212 tests, 70 operators and 26 fields, 10 simulator steps, 6 frozen gates, five ways in">
  <img src="docs/readme/card-languages.svg" width="49%" alt="Code by language: Python 81.8%, JavaScript 8.4%, Markdown 7.1%, CSS 2.0%, HTML 0.7%">
</p>

## 🧰 Built with

<div align="center">

**Engine** &nbsp; <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy"> <img src="https://img.shields.io/badge/Numba-00A3E0?style=for-the-badge&logo=numba&logoColor=white" alt="Numba"> <img src="https://img.shields.io/badge/DuckDB-FFF000?style=for-the-badge&logo=duckdb&logoColor=black" alt="DuckDB">

**Studio and apps** &nbsp; <img src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI"> <img src="https://img.shields.io/badge/JavaScript-F7DF1E?style=for-the-badge&logo=javascript&logoColor=black" alt="JavaScript"> <img src="https://img.shields.io/badge/Plotly-3F4F75?style=for-the-badge&logo=plotly&logoColor=white" alt="Plotly">

**Data and quality** &nbsp; <img src="https://img.shields.io/badge/yfinance-optional-6001D2?style=for-the-badge" alt="yfinance (optional)"> <img src="https://img.shields.io/badge/pytest-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white" alt="pytest"> <img src="https://img.shields.io/badge/Ruff-D7FF64?style=for-the-badge&logo=ruff&logoColor=black" alt="Ruff"> <img src="https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white" alt="Docker">
<img src="https://img.shields.io/badge/GitHub%20Actions-2088FF?style=for-the-badge&logo=githubactions&logoColor=white" alt="GitHub Actions">

</div>

## ✨ Features

- [x] **`fastexpr` language**: cross-sectional, time-series, group, vector, trading, fundamentals, news, sentiment and options operators, with unit checks and depth guards
- [x] **Seeded synthetic panel**: GJR-GARCH-t volatility, dated stress regimes, delistings, point-in-time fundamentals, sparse news, options surfaces
- [x] **Optional real data** through `yfinance`, and an offline-first **SEC Company Facts** adapter on a bi-temporal DuckDB store
- [x] **Ten-step simulator** with a strict one-day delay, Numba kernels and a NumPy fallback
- [x] **Six frozen promotion gates**, versioned with `GATE_VERSION` and guarded by `tests/test_gates_invariant.py`
- [x] **Two execution lenses**: a Fast Gate for screening and a High-Fidelity cost and impact diagnostic that never touches a gate
- [x] **Selection statistics**: Deflated Sharpe, probability of backtest overfitting, Romano-Wolf StepM, White's reality check, a trial registry
- [x] **Research loop**: Ideator and Optimizer teams, grammar-constrained genetic programming, multi-round competitions with a lessons log
- [x] **Five ways in**: Web Studio, CLI, Python SDK, AI agents (also over MCP) and the competition runner, all writing the same artifact
- [x] **Private by default**: public artifacts store a SHA-256 hash of the expression, and `audit` checks for leaks
- [ ] More real simulator-versus-platform pairs to close magnitude gaps on thin single legs
- [ ] G6 coverage and G7 earnings-event receivers, once platform exports are supplied
- [ ] Extended codebooks and tenors (`iv_120/20`, `rnd`, `fnd6`, flag fields)
- [ ] High-Fidelity calibration against real implementation-shortfall data

<p align="center"><img src="docs/readme/divider.svg" width="100%" alt=""></p>

## 📑 Contents

<table>
<tr>
<td valign="top" width="33%">

**Understand**
1. [Project status](#-1-project-status)
2. [Scope and design principles](#-2-scope-and-design-principles)
3. [Capabilities](#-3-capabilities)
4. [Architecture](#-4-architecture)
5. [What a run looks like](#-5-what-a-run-looks-like)

</td>
<td valign="top" width="33%">

**Use**

6. [Quickstart](#-6-quickstart)
7. [Installation](#-7-installation)
8. [Alpha expressions](#-8-alpha-expressions)
9. [Simulation and configuration](#-9-simulation-and-configuration)
10. [Command-line interface](#-10-command-line-interface)
11. [Web Studio and Python SDK](#-11-web-studio--python-sdk)
12. [AI agents](#-12-ai-agents)
13. [Competition workflow](#-13-competition-workflow)

</td>
<td valign="top" width="33%">

**Trust and maintain**

14. [Run artifacts](#-14-run-artifacts)
15. [Dashboard and reports](#-15-dashboard-and-reports)
16. [Data and point-in-time safety](#-16-data-and-point-in-time-safety)
17. [Calibration](#-17-calibration)
18. [Testing and CI](#-18-testing-and-continuous-integration)
19. [Repository layout](#-19-repository-layout)
20. [Privacy and data governance](#-20-privacy-copyright-and-data-governance)
21. [Limitations](#-21-limitations-and-deferred-work)
22. [Author and license](#-22-author-and-license)
23. [References](#-23-references)

</td>
</tr>
</table>

<p align="center"><img src="docs/readme/divider.svg" width="100%" alt=""></p>

## 🟢 1. Project status

The implemented research stack is operational and covered by the test suite.
The latest verified baseline is:

- Python 3.13
- 212 tests passed
- 11 warnings, with no test failures
- Pinned NumPy, yfinance, pytest, Numba, llvmlite, and DuckDB dependencies
- GitHub Actions CI on Python 3.13
- Docker test image available through `Dockerfile`

The repository is intentionally research-oriented. Passing the local suite does
not establish live-trading readiness, data-vendor compliance, or profitability.

## 🧭 2. Scope and design principles

### Gate invariance

Existing promotion gates must not be loosened to improve pass rates. Thresholds
are centralized in `src/lucid_alpha/core/config.py`, versioned with `GATE_VERSION`, and protected by
`tests/test_gates_invariant.py`. Tightening a gate is allowed; silently weakening
one is a defect.

### Artifact-first research

Every CLI simulation can produce a complete run directory containing machine-
readable JSON/CSV source data and human-readable reports. Reports are views over
those artifacts, not the primary record of a result.

### Point-in-time correctness

Fundamentals and revisions are served using publication/effective dates. A
backtest must not use a value that was not available at the simulated decision
time.

### Diagnostic separation

Raw PnL, the linear cost lens, and High-Fidelity execution PnL are reported
separately. Diagnostic cost and impact calculations never change the frozen
promotion gates.

### Privacy by default

Public artifacts contain an SHA-256 `expression_hash`, not the original alpha
expression. The original expression is written only when
`--include-private` is explicitly supplied.

### Reproducibility

Seeds, settings, dataset identifiers, engine metadata, Git SHA, and generated
timestamps are recorded in the run manifest and provenance files. Synthetic
runs are reproducible for a fixed code revision and dependency environment.

## 🧩 3. Capabilities

### Expression language

`src/lucid_alpha/engine/fastexpr/` implements a parser/evaluator with:

- Arithmetic, comparisons, boolean expressions, negation, and ternary syntax.
- Multi-statement scripts with local intermediate values.
- Cross-sectional operators such as `rank`, `zscore`, `quantile`, `scale`, and
  `bucket`.
- Time-series operators such as `ts_mean`, `ts_decay_linear`, `ts_delta`,
  `ts_zscore`, `ts_rank`, `ts_std_dev`, and backfill operators.
- Group operators such as `group_neutralize` and `group_vector_neut`.
- Vector operators such as `vec_avg`, `vec_sum`, `vec_max`, `vec_min`, and
  `vector_neut`.
- Trading operators such as `trade_when`, `hump`, and `truncate`.
- Unit checking with `unitHandling=VERIFY` or `unitHandling=OFF`.
- Parser depth and expression-complexity guards.

### Synthetic data

`src/lucid_alpha/data/data_gen/` creates deterministic panels with:

- Seeded multi-asset OHLCV data.
- GJR-GARCH-t style volatility behavior.
- Dated stress and bear regimes.
- Portable panic behavior for stress testing.
- Quarterly fundamentals served through point-in-time revision grids.
- Tenor-graded options and implied-volatility fields.
- Sparse news and sentiment fields.
- Approximately 2% annual delisting behavior.
- Validation through `validate_panel`.

Synthetic data is useful for deterministic tests and controlled experiments. It
is not a substitute for a licensed historical market database.

### Real data

`src/lucid_alpha/data/real_data.py` and `src/lucid_alpha/data/providers.py` support a `yfinance`-backed provider. Real
data is downloaded on demand, cached locally under `cache/`, and is not treated
as a redistribution asset. The real-data path also provides synthetic overlays
for fields that are not supplied by the selected market-data source. These
overlays must not be mistaken for vendor-observed fundamentals, news, or
options data.

### Simulation pipeline

`src/lucid_alpha/engine/simulator/` follows the configured sequence:

1. Parse and evaluate the expression.
2. Apply universe selection and liquidity handling.
3. Apply pasteurization and missing-value handling.
4. Apply neutralization.
5. Apply decay and truncation.
6. Apply the configured signal delay.
7. Normalize the portfolio book.
8. Calculate daily PnL and turnover.
9. Calculate performance, risk, sub-universe, yearly, and correlation metrics.
10. Evaluate the frozen promotion gates.

Reported measures include Sharpe, Fitness, turnover, returns, drawdown, margin,
weight concentration, concentration dates, sub-universe Sharpe, rolling
self-correlation, yearly and IS/TEST/OS summaries, and long/short counts.

### Promotion gates

The default gate values in `src/lucid_alpha/core/config.py` are:

| Gate | Default rule |
|---|---:|
| Sharpe | Strictly greater than `1.25` |
| Fitness | Strictly greater than `1.0` |
| Turnover | Inclusive range `1%` to `70%` |
| Weight concentration | Maximum `10%` of book |
| Self-correlation | Maximum `0.70`, with an escape test requiring a `1.10x` Sharpe improvement over every correlated reference |
| Self-correlation window | Four years of daily PnL changes |
| Sub-universe Sharpe | `0.75 * sqrt(sub_size / alpha_size) * alpha_sharpe` |
| Fitness turnover floor | `max(turnover, 0.125)` |

Sub-universe membership and universe sizes are explicit approximations unless
dated constituent data is supplied. Every constant is centralized, and
provenance labels distinguish sourced values from values requiring empirical
validation.

### Execution modes

| Mode | Purpose | Affects gates? |
|---|---|---|
| `fast_gate` | Fast Brain-shaped screening and promotion calculations | Yes, this is the gate path |
| `high_fidelity` | Fills, spread, commissions, participation, and impact diagnostics | No, diagnostic only |

The High-Fidelity layer exposes spread, urgency, permanent impact, temporary
impact, participation, commission, and optional portfolio-notional settings.
These defaults are explicitly approximate until calibrated against real
implementation-shortfall data.

### Agent research loop

`lucid_alpha.research.agents` and `lucid_alpha.research.competition` implement a structured research loop:

- Ideator teams propose expressions from balanced template families.
- Optimizers diagnose failed components before changing them.
- Component legs are tested independently before combination.
- Combined expressions are compared with their individual legs.
- Duplicate expression skeletons are filtered across rounds.
- Near-miss candidates can enter a bounded rescue pool.
- Repeated dead ends are written to a lessons log.
- Passed gates are still subject to lineage and statistical promotion checks.

`lucid_alpha.research.gp` provides grammar-constrained genetic-programming proposals and a Pareto
hall of fame. GP proposes candidates; it does not bypass the simulator gates.

### Statistical selection controls

`lucid_alpha.stats.selection` contains controls intended to reduce false discoveries and
multiple-testing optimism:

- Bailey and Lopez de Prado Deflated Sharpe Ratio.
- Promotion blocking when trial lineage or trial count is missing.
- Probability of Backtest Overfitting using CSCV-style analysis.
- Stationary bootstrap utilities.
- Romano-Wolf StepM family-wise error control.
- Scope-separated trial registries for competitions and GP campaigns.
- Expected-real adjustment from empirical calibration families.

These controls improve research hygiene; they do not prove that an alpha will
work out of sample.

### Risk and market-model modules

- `src/lucid_alpha/models/risk.py`: diagnostic risk statistics, never a replacement for promotion gates.
- `src/lucid_alpha/models/iv_surface.py`: pure-NumPy SSVI-style surface construction and no-arbitrage
  sufficient-condition checks.
- `src/lucid_alpha/data/fundamentals.py`: fundamental transformations and accounting features.
- `src/lucid_alpha/data/sec_pit.py`: offline-first SEC Company Facts/submissions ingestion with an
  explicit User-Agent requirement for network access.
- `src/lucid_alpha/data/pit.py`: bi-temporal revision storage and leak-free DuckDB lookups.
- `src/lucid_alpha/engine/kernels.py`: Numba top-N execution kernels with a NumPy fallback.

## 🧠 4. Architecture

### 4.1 The full pipeline on one page

Every box names the file that does the work. Click the image to open it full size.

<p align="center"><a href="docs/readme/pipeline.svg"><img src="docs/readme/pipeline.svg" width="100%" alt="Detailed Lucid Alpha pipeline: ways in, expression language, market panel, the ten-step simulator, frozen gates, selection and research loop, and run artifacts"></a></p>

### 4.2 Package dependency direction

Each package imports only from the packages to its left. The library never imports `fastexp`; the applications depend on the library. Two lazy imports cross between `engine` and `stats` on purpose: `simulate()` logs every trial to the registry, and the promotion block reuses `failed_criteria()`.

```mermaid
flowchart TB
    subgraph L1[" "]
        direction LR
        core[core<br/>settings, frozen gates] --> models[models<br/>SSVI, risk] --> data[data<br/>panels, PIT, SEC] --> engine[engine<br/>fastexpr, simulator]
    end
    subgraph L2[" "]
        direction LR
        stats[stats<br/>DSR, PBO, StepM] --> research[research<br/>teams, GP, competition] --> reporting[reporting<br/>artifacts, dashboard] --> fastexp[fastexp<br/>Studio, CLI, SDK, agents, MCP]
    end
    L1 -.->|"engine and stats share two lazy imports"| L2
    classDef lib fill:#04120A,stroke:#39FF88,color:#E9FFF3
    classDef app fill:#000000,stroke:#22D3EE,color:#22D3EE
    class core,models,data,engine,stats,research,reporting lib
    class fastexp app
    style L1 fill:none,stroke:none
    style L2 fill:none,stroke:none
    class fastexp app
```

### 4.3 The same flow in plain text

<details>
<summary>Show the text diagram</summary>

```text
Alpha text / JSONL
        |
        v
fastexpr parser and evaluator
        |
        v
Synthetic provider | Real provider | SEC/PIT provider
        |
        v
Simulation pipeline
  universe -> pasteurization -> neutralization -> decay
  -> truncation -> delay -> book normalization -> PnL
        |
        +--> frozen promotion gates
        +--> statistical selection and lineage controls
        +--> raw/cost/High-Fidelity diagnostic series
        |
        v
Artifact builder
  JSON + CSV + SVG report + Plotly dashboard + manifest
        |
        +--> audit
        +--> compare
        +--> calibration
        +--> competition leaderboard
```

</details>

The simulator does not import a plotting library or a browser runtime. The
rendering boundary is `src/lucid_alpha/reporting/`; this keeps the engine usable in minimal
environments and prevents visualization logic from changing gate calculations.

## 📈 5. What a run looks like

These figures come from four real runs of this repository's own CLI on the seeded synthetic panel. They are here to show how the lab behaves, not as claims about any market.

```bash
python -m fastexp.cli batch --input alphas.jsonl --seed 11 --dataset synthetic --mode fast_gate
```

### Every gate, every alpha

<p align="center"><img src="docs/readme/gate-ledger.png" width="100%" alt="Gate ledger for four alphas: none passes all six gates"></p>

The short-horizon reversal `-ts_zscore(returns, 21)` has a Sharpe of 3.29 and a fitness of 1.72, and still fails three gates: it trades 81% of the book a day, its edge does not hold in the sub-universe, and it is too close to a reference alpha. That is the point of the gates: a single impressive number does not get an alpha promoted.

### Two lenses on the same run

<p align="center"><img src="docs/readme/equity-lenses.png" width="100%" alt="Cumulative PnL of the reversal alpha: raw PnL rises to +33% while the linear-cost lens falls to -28%"></p>

The raw PnL climbs steadily; the linear cost lens, stored alongside it in `equity_curve.csv`, shows that the same turnover would lose money once trading costs are charged. Lucid Alpha reports both and lets neither silently replace the other.

### The formulas behind the gate numbers

The annualised Sharpe ratio of daily PnL $`p_t`$, and the fitness that rewards return per unit of turnover (with turnover floored at 12.5%):

```math
S = \sqrt{252}\,\frac{\bar p}{\sigma_p}, \qquad \text{Fitness} = S\,\sqrt{\frac{|R|}{\max(\text{TO},\ 0.125)}}
```

An alpha with Sharpe $`S`$ on a universe of size $`n`$ must keep a Sharpe above this cutoff on a sub-universe of size $`n_{\text{sub}}`$:

```math
S_{\text{sub}} > 0.75\,\sqrt{\frac{n_{\text{sub}}}{n}}\;S
```

<p align="center"><img src="docs/readme/divider.svg" width="100%" alt=""></p>

## 🚀 6. Quickstart

Run a three-round synthetic competition using the fixed reference pool:

```bash
python -m lucid_alpha 3
```

Run the same workflow with the optional real-data provider:

```bash
python -m lucid_alpha 3 --real
```

Real-data mode downloads through `yfinance`, uses a smaller default panel, and
may be affected by provider availability, historical revisions, throttling, and
provider terms.

Load simulation settings from JSON:

```bash
python -m lucid_alpha 3 --settings my_settings.json
```

Example settings file:

```json
{
  "region": "USA",
  "universe": "TOP3000",
  "delay": 1,
  "decay": 4,
  "truncation": 0.1,
  "neutralization": "INDUSTRY",
  "pasteurization": "ON",
  "nanHandling": "ON",
  "unitHandling": "VERIFY",
  "language": "FASTEXPR",
  "instrumentType": "EQUITY"
}
```

Competition outputs are written under `reports/`, including round summaries,
leaderboards, trial records, walk-forward results, and lessons. Regenerable
outputs are ignored by Git according to `.gitignore`.

## 📦 7. Installation

### Requirements

- Python 3.13.
- A virtual environment is recommended.
- Network access is needed only for optional real-data downloads or SEC ingestion.
- Synthetic tests do not require market-data network access.

### Windows PowerShell

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

### macOS/Linux

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

Dependencies are pinned in `requirements.txt` for reproducible CI and local
testing:

| Package | Use |
|---|---|
| NumPy | Array computation and numerical simulation |
| yfinance | Optional real historical market-data provider |
| pytest | Test suite |
| Numba | Optional accelerated execution kernels |
| llvmlite | Pinned Numba backend |
| DuckDB | Point-in-time and SEC revision queries |

### Docker

The supplied Dockerfile installs the pinned dependencies and runs the test
suite by default:

```bash
docker build -t lucid-alpha .
docker run --rm lucid-alpha
```

or simply `make docker`.

## ✍ 8. Alpha expressions

Create a text file such as `alpha.txt`:

```text
rank(ts_zscore(close, 120))
```

Other examples:

```text
-ts_zscore(returns, 21)
rank(ts_backfill(ebitda, 63) / ts_backfill(assets, 63))
rank(volume / ts_mean(volume, 20))
```

Expressions may use fields generated by the selected provider and operators
implemented by `src/lucid_alpha/engine/fastexpr/`. Unsupported fields or invalid unit combinations
fail explicitly rather than silently creating a result.

When writing multi-step expressions, use the parser's supported statement and
local-value syntax. Keep expressions small enough for the parser and GP depth
guards. The canonical expression identity in public artifacts is its SHA-256
hash.

## ⚙ 9. Simulation and configuration

`SimulationSettings` is the first-class configuration schema in `src/lucid_alpha/core/config.py`.
The default values are:

```text
region          = USA
universe        = TOP3000
truncation      = 0.1
neutralization  = INDUSTRY
pasteurization  = ON
nanHandling     = ON
unitHandling    = VERIFY
language        = FASTEXPR
instrumentType  = EQUITY
```

`ExecutionSettings` is separate because High-Fidelity execution is diagnostic.
Its controls include `spread_bps`, `urgency`, `lambda_perm`, `eta_temp`,
`alpha`, `max_participation`, `commission_bps`, and
`portfolio_notional`.

Important conventions:

- Annualized PnL is measured as a fraction of invested book, where invested book
  is `book / 2`.
- Fitness uses the exact `max(turnover, 0.125)` floor.
- Delay is a strict weight lag; the default delay is `1`.
- Turnover uses the gross traded-weight convention.
- `adv20` represents dollar volume. Liquidity checks should use
  `(volume * close) > adv20`.
- High-Fidelity impact and cost assumptions are not promotion gates.

## 📟 10. Command-line interface

The artifact-first CLI is available without installing a separate package:

```bash
python -m fastexp.cli COMMAND [OPTIONS]
```

### Simulate one expression

```bash
python -m fastexp.cli simulate \
  --expr-file alpha.txt \
  --seed 11 \
  --dataset synthetic \
  --mode fast_gate \
  --output reports/runs
```

Options:

- `--expr-file`: required expression text file.
- `--seed`: deterministic panel seed; default `11`.
- `--dataset`: `synthetic` or `real`.
- `--mode`: `fast_gate` or `high_fidelity`.
- `--output`: artifact root; default `reports/runs`.
- `--include-private`: include the raw expression in provenance files.
- `--verbose`: expose additional diagnostic output.

### Batch simulation

Create `alphas.jsonl` with one JSON object per line:

```json
{"name": "momentum", "expression": "rank(ts_zscore(close, 120))"}
{"name": "reversal", "expr": "-ts_zscore(returns, 21)"}
```

Run it:

```bash
python -m fastexp.cli batch \
  --input alphas.jsonl \
  --seed 11 \
  --dataset synthetic \
  --mode fast_gate
```

Blank lines are skipped. Each valid expression receives its own run artifact.

Each line may also carry a `name`, `family`, `hypothesis`, and its own settings
(nested under `settings` or as top-level keys such as `decay` or
`neutralization`); per-line settings override the batch-wide flags:

```json
{"name": "mom_q", "family": "momentum", "hypothesis": "slow drift persists", "expression": "rank(ts_zscore(close, 60))", "decay": 2, "neutralization": "SUBINDUSTRY"}
```

`name` and `family` are recorded in the run manifest; `hypothesis` only with
`--include-private`. Every run also gets a `run_key` (hash of expression, full
settings, dataset and mode). `--resume` skips lines whose `run_key` already has
a finished run under `--output`, so an interrupted batch can be restarted. A
line that fails (bad settings, engine error) is recorded as an `ERROR` run and
the batch continues. Each run prints a `RESULT_JSON {...}` line with its run
id and status for programmatic callers.

By default `simulate` and `batch` load the fixed reference pool so the
self-correlation gate is evaluated; `--no-refs` skips it and marks the gate
`NOT EVALUATED`.

### Summarize runs

```bash
python -m fastexp.cli report --output reports/runs [--status PASS] [--family momentum] [--csv runs.csv]
```

Prints one row per run (status, labels, settings, Sharpe, Fitness, turnover,
failed gates) sorted by family and fitness.

### Compare two runs

`compare` accepts run-directory paths and writes a JSON metric comparison:

```bash
python -m fastexp.cli compare \
  --run-id reports/runs/RUN_A \
  --run-id-b reports/runs/RUN_B
```

The output includes metric A, metric B, and the numeric delta where available.

### Audit a run

Audit by run-directory path or by run ID beneath the configured output root:

```bash
python -m fastexp.cli audit --run-id reports/runs/RUN_A
python -m fastexp.cli audit --run-id RUN_A --output reports/runs
```

The audit checks the manifest, required files, private-data flag, and expression
leakage in provenance.

## 💻 11. Web Studio & Python SDK

Lucid Alpha ships a zero-CLI **Web Studio** and a matching **Python SDK** so
researchers can build, run, track, and compare simulations without touching the
shell — while producing the exact same immutable `reports/runs/<run_id>/`
artifacts as the CLI. Both wrap the existing engine; neither modifies the
simulation math or gate logic.

### Web Studio

Start the local server:

```bash
python -m fastexp.server                # http://127.0.0.1:8000
python -m fastexp.server --port 9000
```

The studio is a full lab website covering every stage of the pipeline: Studio,
Runs and run pages, Compare, Agents, Competition, GP and walk-forward,
Selection controls, Calibration, Model risk, Gates and settings, Data and
fields, and an Operators reference for every function the evaluator supports. Page-by-page
detail, the `/api/v1/lab/*` endpoints and the JavaScript extension points are in
[`src/fastexp/web/README.md`](src/fastexp/web/README.md).

The Studio page provides:

- **Expression editor** — Monaco with autocomplete and hover docs for every
  operator and every panel field (a plain editor is used if the CDN is
  unreachable), plus a server-side parse check that reports node count, fields,
  family and unit issues. Parse errors never block a run.
- **Preset templates**, the **settings** form (dataset, execution lens, seed,
  universe, neutralization, truncation, decay, keep-raw-expression toggle) and
  **batch** input with `.txt` / `.jsonl` drag and drop.
- **Pipeline strip and gate ledger** — the nine simulation stages, and each gate
  drawn on its own scale against its frozen threshold for the latest run.
- **Jobs and live output** — per-job status, Stop, Open run, and the streamed
  console over a WebSocket.

Backend endpoints (local-first FastAPI service, `src/fastexp/server.py`):

| Endpoint | Purpose |
|---|---|
| `POST /api/v1/simulate` | Start a single-expression run |
| `POST /api/v1/batch` | Start a batch from a JSON list of expressions |
| `POST /api/v1/batch/upload` | Start a batch from an uploaded `.txt`/`.jsonl` file |
| `GET /api/v1/runs` | List artifact runs |
| `GET /api/v1/jobs` / `GET /api/v1/jobs/{id}` | List / poll execution jobs |
| `GET /api/v1/ws/logs/{job_id}` | WebSocket live stdout/stderr stream |
| `POST /api/v1/runs/stop` | Terminate a running job |
| `GET /api/v1/operators` / `GET /api/v1/templates` | Editor autocomplete/docs data |

### Python SDK

For Jupyter notebooks and scripts, the same engine is available as:

```python
import fastexp as fe

run = fe.simulate(expr="rank(ts_zscore(close, 120))",
                  dataset="synthetic", mode="fast_gate", seed=11)

run.show_dashboard()      # interactive Plotly dashboard inline (Jupyter)
run.show_report()         # static SVG report (offline-safe, always renders)
df = run.equity_curve     # pandas.DataFrame (list-of-dicts fallback without pandas)
print(run.run_id, run.status, run.metrics)
```

A `Run` exposes `run_id`, `status`, `passed`, `metrics`, `criteria`,
`manifest`, `summary`, and the tabular artifacts `equity_curve`, `drawdown`,
`exposures`, `yearly`, and `periods`. `fe.batch(expressions)` returns a list of
`Run` objects. SDK runs reuse `simulator.simulate` + `reporting.build_run_artifact`,
so they are byte-compatible with CLI and Studio runs.

> The SDK is lazy-loaded: `import fastexp` stays lightweight, and `pandas` /
> `IPython` are only imported when `Run` display or DataFrame access is used.
> The Web Studio adds `fastapi`, `uvicorn`, `websockets`, `python-multipart`, and
> `httpx` (test client) to `requirements.txt`; the core engine and test suite
> remain dependency-light.

## 🤖 12. AI agents

An agent layer (`src/fastexp/agents/`) lets an AI agent drive the whole pipeline:
validate expressions, simulate them, read gate results, apply targeted fixes,
and check promotion. It runs on Claude when Anthropic credentials are present
(`ant auth login` or `ANTHROPIC_API_KEY`) and falls back to a deterministic
offline planner otherwise, so it works in CI and without network access.

- Web Studio: `python -m fastexp.server`, then open `/agents`.
- CLI: `python -m fastexp.cli agent --goal "Find a quality alpha that passes all gates"`.
- SDK: `fe.agent("...", persona="optimizer", expression="-ts_zscore(returns, 5)")`.
- MCP (Claude Code, Claude Desktop): `python -m fastexp.mcp_server`.

Personas: researcher, optimizer, auditor, copilot. Agents cannot change gates,
every agent simulation is a logged trial (so DSR stays honest), and each
session has a simulation budget. Full guide: [docs/AGENTS.md](docs/AGENTS.md).

## 🏁 13. Competition workflow

`python -m lucid_alpha` (source: `src/lucid_alpha/cli.py`) is the high-level competition entry point:

1. Build a synthetic or real panel.
2. Build the fixed reference alpha pool.
3. Create seeded Ideator/Optimizer teams.
4. Run the requested number of rounds.
5. Diagnose and optimize proposals.
6. Apply all simulation gates.
7. Apply lineage, DSR, expected-real, and multiple-testing promotion controls.
8. Record passers, near misses, lessons, and leaderboard results.

The competition is pass-only: candidates that fail required gates do not enter
the promoted history merely because they have a high score on another metric.
An alpha that passes raw gates can still be blocked if its trial lineage or
statistical evidence is insufficient.

## 🗂 14. Run artifacts

Each call to `build_run_artifact` creates:

```text
reports/runs/<run_id>/
|-- manifest.json
|-- summary.json
|-- gates.json
|-- provenance.json
|-- metrics.csv
|-- yearly.csv
|-- periods.csv
|-- equity_curve.csv
|-- drawdown.csv
|-- exposures.csv
|-- report.html
|-- dashboard.html
`-- charts/
    |-- equity_curve.html
    |-- drawdown.html
    |-- rolling_sharpe.html
    |-- turnover.html
    `-- exposures.html
```

### JSON files

- `manifest.json`: run ID, Git SHA, dataset ID, expression hash, settings,
  seed, mode, timestamp, privacy flag, and status.
- `summary.json`: executive metrics, criteria, periods, yearly results, risk,
  High-Fidelity diagnostics, and optional extra metrics.
- `gates.json`: gate-by-gate values, thresholds, and pass/fail decisions.
- `provenance.json`: reproducibility metadata and optional private expression.

### CSV files

- `metrics.csv`: scalar performance and risk metrics.
- `yearly.csv`: yearly performance and counts.
- `periods.csv`: IS/TEST/OS or configured period results.
- `equity_curve.csv`: date-aligned raw, cost, and optional diagnostic PnL.
- `drawdown.csv`: date-aligned drawdown series.
- `exposures.csv`: gross, long, short, net, active-name, maximum-weight, and
  concentration series.

### Status values

Artifacts can be marked `PASS`, `FAIL`, `BLOCKED`, or `ERROR`. `PASS` means the
simulation gates passed; promotion controls and downstream research decisions
may still impose additional restrictions.

## 📊 15. Dashboard and reports

`report.html` is a static SVG report designed to open offline without Plotly or
other browser dependencies.

`dashboard.html` is a read-only Plotly dashboard generated from the same run
data. It provides:

- Overview gate chips and decision status.
- Equity and PnL lenses.
- Raw, linear-cost, and High-Fidelity diagnostic overlays.
- Drawdown, rolling Sharpe, and turnover.
- Gross, long, short, and net exposures.
- Concentration and active-name diagnostics.
- Yearly Sharpe bars.
- Monthly PnL heatmap.
- Daily PnL histogram.
- Responsive layout for desktop and mobile widths.
- Dark institutional visual theme.
- URL-synchronized tabs, for example `dashboard.html?tab=equity`.
- Keyboard tab shortcuts `1` through `5`.
- Plotly hover, scroll zoom, and range sliders.

Plotly is loaded from the pinned CDN URL at runtime. If external browser assets
are unavailable, use `report.html` or the CSV/JSON files directly.

The Web Studio (`python -m fastexp.server`) adds a runs catalog, per-run
pages, two-run comparison and an artifact audit view over the same files; see
[`src/fastexp/web/README.md`](src/fastexp/web/README.md).

## 🕰 16. Data and point-in-time safety

### PIT fundamentals

`src/lucid_alpha/data/pit.py` stores revision logs with effective and publication timestamps. Lookup
functions return the latest value that was actually available at the simulated
decision time. `validate_pit` checks ordering and leak-free behavior.

### SEC ingestion

`src/lucid_alpha/data/sec_pit.py` is deliberately separate from panel generation. It can ingest SEC
Company Facts and submissions JSON into append-only DuckDB tables. Network access
is opt-in and requires an explicit application-identifying User-Agent containing
a contact email. No API token is accepted or required by the adapter.

### Real-data provider

The provider interface in `src/lucid_alpha/data/providers.py` separates data acquisition from the
simulator. This makes it possible to replace `yfinance` with a licensed vendor,
an internal export, or a logged research dataset without changing the engine
contract.

## 🎯 17. Calibration

`src/lucid_alpha/stats/calibration.py` stores paired simulator predictions and real observations. It
supports:

- JSONL calibration records.
- Summary statistics by family.
- Expected-real metric adjustments.
- Turnover-law calibration.
- Family classification for promotion diagnostics.

The repository includes receiver paths for future Brain export data, including
coverage and earnings-event inputs. Those receivers are intentionally local and
gitignored until real records are supplied. User-provided private calibration
records must not be committed.

The calibration workflow is empirical rather than authoritative. An adjustment
table is only as credible as the number, quality, and representativeness of its
paired observations.

## 🧪 18. Testing and continuous integration

Run the complete suite:

```bash
python -m pytest tests/ -q
```

Run a focused subsystem suite:

```bash
python -m pytest tests/test_reporting.py -q
python -m pytest tests/test_gates_invariant.py tests/test_simulator.py -q
```

Compile the main Python entry points:

```bash
python -m compileall -q src
```

The test suite covers:

- Expression parsing and evaluation.
- GP generation and Pareto behavior.
- Synthetic data generation and validation.
- Agent logic and diagnosis.
- Simulation metrics and gate invariants.
- Dual-mode execution.
- Fundamentals, options, PIT, and SEC adapters.
- Risk calculations and statistical selection controls.
- Artifact schemas, privacy redaction, CSV alignment, comparison, and CLI use.

GitHub Actions installs `requirements.txt` on Ubuntu with Python 3.13 and runs
the full test suite. Tests are synthetic-only and do not require network access.

## 📁 19. Repository layout

| Path | Responsibility |
|---|---|
| `src/lucid_alpha/core/` | Versioned settings, cutoffs, gate invariants (`config.py`), paths and `.env` loading |
| `src/lucid_alpha/models/` | SSVI implied-volatility surfaces and diagnostic risk models |
| `src/lucid_alpha/data/` | Synthetic generator, yfinance provider, provider interface, PIT store, SEC adapter, fundamentals |
| `src/lucid_alpha/engine/` | FASTEXPR parser/evaluator, simulation + gate pipeline, Numba kernels |
| `src/lucid_alpha/stats/` | Deflated Sharpe, PBO, StepM, trial registry, promotion block, calibration |
| `src/lucid_alpha/research/` | Ideator/Optimizer teams, multi-round competition, genetic programming |
| `src/lucid_alpha/validate.py` | End-to-end engine self-checks |
| `src/lucid_alpha/reporting/` | Artifact writer, static SVG report, Plotly dashboard, compare and audit support |
| `src/lucid_alpha/cli.py` | Research competition entry point (`python -m lucid_alpha`) |
| `src/fastexp/` | Applications: CLI, Web Studio server + frontend, SDK, AI agents, MCP server |
| `tests/` | Unit, integration, governance, reporting, studio/SDK and agent tests |
| `scripts/` | Calibration, walk-forward, GP campaign, family-grid, debugging and context utilities |
| `data/calibration/` | Calibration schema and JSONL records; private files are ignored |
| `data/cache/` | Downloaded market-data snapshots; ignored by Git |
| `docs/` | Agent guide, architecture and module map, risk register, archived research results |
| `reports/` | Generated run artifacts, trial and lesson logs; ignored by Git |
| `pyproject.toml` | Package metadata, optional extras, console scripts, pytest/ruff config |
| `requirements.txt` | Pinned environment used by CI and Docker |
| `.env.example` | Environment variables (agent credentials, path overrides) |
| `Makefile` | install, test, lint, studio, mcp, competition, docker |
| `Dockerfile` | Reproducible test container |
| `.github/workflows/ci.yml` | Continuous integration workflow |

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the package dependency rules and the old-to-new module map.

## 🔒 20. Privacy, copyright, and data governance

### Expression privacy

The default artifact path writes only an expression hash. Use
`--include-private` only when the output directory is access-controlled and the
expression owner has authorized storage of the original text.

### Secrets

Do not put API keys, credentials, proprietary exports, private Brain records,
or confidential expressions in tracked files. The repository ignores local
cache, private calibration, unsubmitted records, generated runs, and
`context.json`.

### Third-party data

Downloaded market data is not automatically redistributable merely because the
Python client is open source. Users are responsible for complying with the
terms of the data provider, including Yahoo Finance/yfinance usage conditions,
SEC rate limits, applicable exchange terms, and any internal data license.

### Names and trademarks

WorldQuant and Brain are referenced only to describe the research inspiration
and compatibility target. Lucid Alpha is independent and is not endorsed by,
sponsored by, or affiliated with WorldQuant. No WorldQuant source code, private
records, credentials, logos, or proprietary documentation are included.

The source code in this repository was written for this project. Third-party
packages remain under their own licenses and are not relicensed by the Lucid Alpha
MIT license. Plotly is loaded from its public CDN and is not copied into this
repository. CSS font-family names are references only; no font files are
bundled.

## 🚧 21. Limitations and deferred work

The following are known limitations or intentionally deferred work, not hidden
features:

- The implementation is a Brain-style proxy, not an official Brain engine.
- Synthetic fields and approximated universe membership require empirical
  calibration against licensed historical data.
- Real-data mode uses `yfinance` and may not provide point-in-time fundamentals,
  historical index membership, corporate-action completeness, or institutional
  options/news coverage.
- High-Fidelity execution is diagnostic until implementation-shortfall pairs are
  available.
- Additional real pairs are needed to close remaining sim-versus-real magnitude
  gaps for thin single legs and to recalibrate pair correlations.
- G6 coverage and G7 earnings-event receivers await supplied Brain exports.
- Some extended codebooks and tenors remain deferred, including additional
  `iv_120/20`, `rnd`, `fnd6`, and flag fields.
- There is no live order-routing, broker, execution, or capital-management
  integration.
- No backtest result should be interpreted as a forecast, recommendation, or
  guarantee of future performance.

## 📜 22. Author and license

### Author and maintainer

**Almighty123404** (https://github.com/Almighty123404) is the repository owner and maintainer. 

### License

Copyright (c) 2026 Almighty123404.

This project is released under the MIT License. The complete legal text is in
[`LICENSE`](LICENSE). The MIT license applies to the original Lucid Alpha source in
this repository; it does not change the licenses or terms of third-party
packages, external data, or referenced research.

For a production distribution, preserve the `LICENSE` file, retain copyright
and attribution notices, and include the relevant third-party notices required
by the dependency licenses.

## 📚 23. References

The project uses the following public documentation and research references for
concepts, implementation guidance, or attribution. References do not imply
affiliation or endorsement.

### Research and methodology

1. WorldQuant Brain platform, public platform overview and terminology:
   <https://platform.worldquantbrain.com/>
2. Bailey, D. H. and Lopez de Prado, M. (2014), "The Deflated Sharpe Ratio:
   Correcting for Selection Bias, Backtest Overfitting, and Non-Normality":
   <https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2460551>
3. Bailey, D. H., Borwein, J. M., de Prado, M. L., and Zhu, Q. J. (2017),
   "The Probability of Backtest Overfitting":
   <https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2326253>
4. Romano, J. P. and Wolf, M. (2005), "Stepwise Multiple Testing as Formalized
   Data Snooping": <https://doi.org/10.1198/016214505000000281>
5. Gatheral, J. and Jacquier, A. (2014), "Arbitrage-free SVI volatility
   surfaces": <https://doi.org/10.1080/14697688.2013.819986>
6. Almgren, R. and Chriss, N. (2001), "Optimal Execution of Portfolio
   Transactions": <https://doi.org/10.1093/rfs/14.2.267>

### Official technical documentation

1. Python documentation: <https://docs.python.org/3/>
2. NumPy documentation: <https://numpy.org/doc/stable/>
3. Numba documentation: <https://numba.readthedocs.io/>
4. DuckDB documentation and ASOF joins:
   <https://duckdb.org/docs/stable/guides/sql_features/asof_join>
5. pytest documentation: <https://docs.pytest.org/>
6. Plotly JavaScript documentation: <https://plotly.com/javascript/>
7. yfinance project and license information:
   <https://github.com/ranaroussi/yfinance>
8. SEC EDGAR APIs and developer documentation:
   <https://www.sec.gov/edgar/sec-api-documentation>
9. SEC Company Facts endpoint documentation:
   <https://www.sec.gov/edgar/sec-api-documentation>

### Related public implementation reference

The S1 relative sub-universe formula was cross-checked against the public
`dafu-zhu/alpha-lab` project during research. Lucid Alpha does not copy source code
from that project:

<https://github.com/dafu-zhu/alpha-lab>

Dependency license text belongs to the respective dependency authors. Consult
the installed package metadata and upstream repositories before redistributing
a packaged environment.

<p align="center"><img src="docs/readme/divider.svg" width="100%" alt=""></p>

<div align="center">

<img src="https://img.shields.io/badge/Research-not%20trading-1F4D3A?style=flat-square&labelColor=050A07" alt="Research, not trading"> <img src="https://img.shields.io/badge/Gates-never%20loosened-0B6E4F?style=flat-square&labelColor=050A07" alt="Gates never loosened"> <img src="https://img.shields.io/badge/Every%20trial-counted-0E7A3E?style=flat-square&labelColor=050A07" alt="Every trial counted">

<sub><a href="#">⬆ Back to top</a></sub>

<img src="docs/readme/footer.svg" width="100%" alt="Lucid Alpha, research and simulation only">

</div>
