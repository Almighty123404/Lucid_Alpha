"""Pipeline tools exposed to agents (LLM or offline) and to MCP clients.

Every tool is a thin, typed wrapper over an existing engine function. The
tools never touch simulation math or gate thresholds:

- simulate_alpha / suggest_fixes call `simulator.simulate`, which logs every
  trial to the TrialRegistry. Agent exploration therefore counts toward
  N_trials and deflates DSR honestly (Invariant 2: no hidden multiplicity).
- Gate thresholds are read-only (`get_gate_thresholds`). No tool can change
  config, overrides, or promotion cutoffs (Invariant 1: gate invariance).
- Public artifacts stay privacy-safe: runs are written with the same
  `build_run_artifact` call as the CLI, `include_private=False` by default.

A tool returns a JSON-serialisable dict. `ToolError` is raised for bad input
or exhausted budgets; the runtime turns it into an error tool_result so the
agent can recover instead of crashing.
"""
from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from lucid_alpha.core.paths import PROJECT_ROOT as REPO_ROOT, RUNS_DIR as DEFAULT_RUNS_DIR  # noqa: E402,F401

DATASETS = ("synthetic", "real")
MODES = ("fast_gate", "high_fidelity")
UNIVERSES = ("TOP3000", "TOP1000", "TOP500", "TOP200")
NEUTRALIZATIONS = ("NONE", "MARKET", "SECTOR", "INDUSTRY", "SUBINDUSTRY", "COUNTRY", "EXCHANGE")
MAX_EXPR_LEN = 2000


class ToolError(Exception):
    """Recoverable tool failure (bad input, budget exhausted, unknown run)."""


# --------------------------------------------------------------------------
# Panel cache: building a 1000-name synthetic panel takes seconds, so one
# panel per (dataset, seed, size) is shared by every agent session.
# --------------------------------------------------------------------------
_PANEL_CACHE: dict = {}
_PANEL_LOCK = threading.Lock()


def build_panel(dataset="synthetic", seed=11, n_stocks=None):
    key = (dataset, int(seed), n_stocks)
    with _PANEL_LOCK:
        if key in _PANEL_CACHE:
            return _PANEL_CACHE[key]
    if dataset == "real":
        from lucid_alpha.data.real_data import generate_real_panel
        panel = generate_real_panel(seed=seed, n_stocks=n_stocks or 200)
    else:
        from lucid_alpha.data.data_gen import generate
        panel = generate(seed=seed, n_stocks=n_stocks or 1000)
    with _PANEL_LOCK:
        _PANEL_CACHE[key] = panel
    return panel


@dataclass
class ToolContext:
    """Per-session state the tools share: data, defaults, budgets, caches."""

    dataset: str = "synthetic"
    seed: int = 11
    n_stocks: int | None = None
    mode: str = "fast_gate"
    settings: dict = field(default_factory=dict)  # universe/neutralization/truncation/decay
    max_simulations: int = 8
    include_private: bool = False
    write_artifacts: bool = True
    runs_dir: str = str(DEFAULT_RUNS_DIR)
    panel: Any = None  # injected panel (tests / notebooks); else built lazily
    on_run: Callable[[dict], None] | None = None  # runtime hook: emit a `run` event

    simulations_used: int = 0
    reps: dict = field(default_factory=dict)  # run_id -> full simulator report
    expr_by_run: dict = field(default_factory=dict)  # run_id -> expression (session-private)
    skeletons: dict = field(default_factory=dict)  # skeleton -> first expression seen
    history: list = field(default_factory=list)  # compact record of every simulation

    def get_panel(self):
        if self.panel is None:
            self.panel = build_panel(self.dataset, self.seed, self.n_stocks)
        return self.panel

    def budget_left(self):
        return max(0, int(self.max_simulations) - int(self.simulations_used))


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _expr_arg(args, key="expression"):
    expr = args.get(key)
    if not isinstance(expr, str) or not expr.strip():
        raise ToolError(f"'{key}' must be a non-empty string")
    expr = expr.strip()
    if len(expr) > MAX_EXPR_LEN:
        raise ToolError(f"'{key}' is longer than {MAX_EXPR_LEN} characters")
    return expr


def _settings_from(ctx, args):
    st = {k: v for k, v in (ctx.settings or {}).items() if v is not None}
    for k in ("universe", "neutralization", "truncation", "decay"):
        if args.get(k) is not None:
            st[k] = args[k]
    if "universe" in st and st["universe"] not in UNIVERSES:
        raise ToolError(f"universe must be one of {list(UNIVERSES)}")
    if "neutralization" in st and st["neutralization"] not in NEUTRALIZATIONS:
        raise ToolError(f"neutralization must be one of {list(NEUTRALIZATIONS)}")
    if "truncation" in st:
        st["truncation"] = float(st["truncation"])
        if not 0.0 < st["truncation"] <= 1.0:
            raise ToolError("truncation must be in (0, 1]")
    if "decay" in st:
        st["decay"] = int(st["decay"])
        if st["decay"] < 0:
            raise ToolError("decay must be >= 0")
    return st or None


def _r(x, n=3):
    try:
        return round(float(x), n)
    except (TypeError, ValueError):
        return x


def compact_report(rep):
    """LLM-sized view of a simulator report (no PnL arrays)."""
    from lucid_alpha.engine.simulator import failed_criteria
    if rep.get("error"):
        return {"error": rep["error"], "passed": False, "failed": ["parse_error"]}
    m = rep.get("metrics", {})
    keep = ("sharpe", "fitness", "turnover_pct", "returns_pct", "drawdown_pct",
            "margin_bps", "weight_concentration_pct", "returns_net_pct")
    gates = {k: {"value": _r(v.get("value")), "requirement": v.get("requirement"),
                 "pass": bool(v.get("pass"))}
             for k, v in rep.get("criteria", {}).items()}
    out = {
        "passed": bool(rep.get("passed")),
        "metrics": {k: _r(m[k]) for k in keep if k in m},
        "gates": gates,
        "failed": failed_criteria(rep),
        "yearly_sharpe": {str(y["year"]): _r(y.get("sharpe"), 2) for y in rep.get("yearly", [])},
        "thin_coverage_years": [y["year"] for y in rep.get("yearly", []) if y.get("thin_coverage")],
    }
    if rep.get("top_corr_ref"):
        out["most_correlated_ref"] = {"name": rep["top_corr_ref"],
                                      "corr": rep.get("top_corr_signed")}
    return out


def _skeleton(expr):
    from lucid_alpha.research.agents import skeleton_of
    return skeleton_of(expr)


def _debiased(rep, expr):
    """DSR with the session's trial count + calibration-adjusted metrics."""
    out = {}
    try:
        from lucid_alpha.stats import selection as sel
        from lucid_alpha.stats.calibration import expected_real_adjustment, family_of_expression, expected_real_metrics
        dsid = rep.get("dataset_id", "")
        n = sel.TrialRegistry().count(dsid, "default") if dsid else 0
        if n >= 1 and rep.get("pnl") is not None:
            out["dsr"] = _r(sel.deflated_sharpe_ratio(list(rep["pnl"]), n), 4)
            out["n_trials"] = n
        env = expected_real_adjustment(family_of_expression(expr))
        adj = expected_real_metrics(rep.get("metrics", {}), env)
        out["expected_real"] = {k: _r(adj.get(k)) for k in ("sharpe", "fitness", "turnover_pct")
                                if adj.get(k) is not None}
    except Exception:  # advisory only; never block a tool on calibration data
        pass
    return out


# --------------------------------------------------------------------------
# tools
# --------------------------------------------------------------------------
def t_list_operators(ctx, args):
    from fastexp.registry import OPERATORS
    q = (args.get("query") or "").lower().strip()
    cat = (args.get("category") or "").lower().strip()
    ops = [o for o in OPERATORS
           if (not q or q in o["name"].lower() or q in o["doc"].lower())
           and (not cat or cat in o["category"].lower())]
    return {"operators": ops, "count": len(ops)}


def t_list_fields(ctx, args):
    from lucid_alpha.research.agents import DIMENSIONS
    try:
        panel = ctx.get_panel()
        fields = sorted(panel.fields)
        vectors = sorted(getattr(panel, "vector_fields", {}) or {})
        groups = sorted(getattr(panel, "groups", {}) or {})
    except Exception as exc:  # pragma: no cover - only when no panel can be built
        raise ToolError(f"could not load the data panel: {exc}")
    q = (args.get("query") or "").lower().strip()
    if q:
        fields = [f for f in fields if q in f]
        vectors = [f for f in vectors if q in f]
    return {
        "dataset": ctx.dataset,
        "matrix_fields": [{"name": f, "dimension": DIMENSIONS.get(f, "LESS")} for f in fields],
        "vector_fields": vectors,
        "group_fields": groups,
        "notes": ("Vector fields need a vec_* reducer (e.g. vec_avg). Group fields are used "
                  "as the second argument of group_* operators. Sparse fundamentals/news/"
                  "options fields usually need ts_backfill."),
    }


def t_get_gate_thresholds(ctx, args):
    from lucid_alpha.core import config
    return {
        "gate_version": config.GATE_VERSION,
        "gates": {k: v for k, v in config.GATE_INVARIANTS.items()},
        "subuniverse_formula": config.CUTOFFS["subuniverse_formula"]["value"],
        "default_settings": dict(config.DEFAULT_SETTINGS),
        "note": ("Read-only. Gates are frozen (gate invariance); agents may improve the "
                 "alpha, never the thresholds."),
    }


def t_list_templates(ctx, args):
    from fastexp.registry import TEMPLATES
    from lucid_alpha.research.agents import TEAM1_TEMPLATES, TEAM2_TEMPLATES
    import numpy as np
    rng = np.random.default_rng(int(args.get("seed", 0) or 0))
    research = []
    for team, tpls in (("Sentiment & Fundamentals", TEAM1_TEMPLATES),
                       ("Microstructure & Volatility", TEAM2_TEMPLATES)):
        for name, builder, rationale in tpls:
            expr = builder(rng) if callable(builder) else builder
            research.append({"name": name, "team": team, "expression": expr,
                             "hypothesis": rationale})
    return {"studio_templates": TEMPLATES, "research_templates": research}


def t_validate_expression(ctx, args):
    from lucid_alpha.engine.fastexpr import parse_program, WQError, iter_nodes, Field
    from lucid_alpha.research.agents import dimension_check, node_count, skeleton_of
    expr = _expr_arg(args)
    try:
        bindings, final = parse_program(expr)
    except WQError as exc:
        return {"valid": False, "error": str(exc)}
    names = set()
    for node in [b.expr for b in bindings] + [final]:
        names |= {n.name for n in iter_nodes(node) if isinstance(n, Field)}
    names -= {b.name for b in bindings}
    unknown = []
    try:
        panel = ctx.get_panel()
        known = set(panel.fields) | set(getattr(panel, "vector_fields", {}) or {}) | \
            set(getattr(panel, "groups", {}) or {})
        unknown = sorted(n for n in names if n not in known and n != "nan")
    except Exception:
        pass
    skel = skeleton_of(expr)
    dup = ctx.skeletons.get(skel) if skel else None
    return {
        "valid": not unknown,
        "error": f"unknown fields: {unknown}" if unknown else None,
        "fields": sorted(names),
        "nodes": node_count(expr),
        "skeleton": skel,
        "dimension_warnings": dimension_check(expr) or [],
        "duplicate_of": dup if dup and dup != expr else None,
    }


def _simulate(ctx, expr, args, *, label="simulate_alpha"):
    if ctx.budget_left() <= 0:
        raise ToolError(f"simulation budget exhausted ({ctx.max_simulations} used). "
                        "Summarise your best result instead of simulating again.")
    mode = args.get("mode") or ctx.mode
    if mode not in MODES:
        raise ToolError(f"mode must be one of {list(MODES)}")
    settings = _settings_from(ctx, args)
    from lucid_alpha.engine.simulator import simulate
    panel = ctx.get_panel()
    ctx.simulations_used += 1
    rep = simulate(expr, panel, (), (), settings=settings, mode=mode)
    skel = _skeleton(expr)
    if skel and skel not in ctx.skeletons:
        ctx.skeletons[skel] = expr
    run_id, run_status = None, ("ERROR" if rep.get("error") else ("PASS" if rep.get("passed") else "FAIL"))
    extra = _debiased(rep, expr) if not rep.get("error") else {}
    if ctx.write_artifacts:
        from lucid_alpha.reporting import build_run_artifact
        os.makedirs(ctx.runs_dir, exist_ok=True)
        run_dir, manifest = build_run_artifact(
            rep, expr, seed=ctx.seed, mode=mode, include_private=ctx.include_private,
            extra=extra, out_root=ctx.runs_dir)
        run_id, run_status = manifest["run_id"], manifest["status"]
    else:
        run_id = f"mem-{len(ctx.reps) + 1:04d}"
    ctx.reps[run_id] = rep
    ctx.expr_by_run[run_id] = expr
    out = {"run_id": run_id, "status": run_status, **compact_report(rep), **extra,
           "simulations_left": ctx.budget_left()}
    if ctx.write_artifacts:
        out["dashboard"] = f"/reports/{run_id}/dashboard.html"
    ctx.history.append({"run_id": run_id, "expression": expr, "status": run_status,
                        "sharpe": out.get("metrics", {}).get("sharpe"),
                        "fitness": out.get("metrics", {}).get("fitness"),
                        "failed": out.get("failed", []), "source": label})
    if ctx.on_run:
        ctx.on_run({"run_id": run_id, "status": run_status, "expression": expr,
                    "metrics": out.get("metrics", {}), "failed": out.get("failed", []),
                    "dashboard": out.get("dashboard")})
    return out, rep


def t_simulate_alpha(ctx, args):
    expr = _expr_arg(args)
    out, _ = _simulate(ctx, expr, args)
    return out


def t_diagnose_components(ctx, args):
    """Standalone diagnostics for each top-level leg (no budget: no artifacts)."""
    from lucid_alpha.engine.fastexpr import parse, WQError
    from lucid_alpha.research.agents import _split_top_components, diagnose_component
    expr = _expr_arg(args)
    try:
        legs = _split_top_components(parse(expr))
    except WQError as exc:
        raise ToolError(f"cannot parse expression: {exc}")
    if len(legs) < 2:
        legs = [expr]
    if ctx.budget_left() < len(legs):
        raise ToolError(f"need {len(legs)} simulations, {ctx.budget_left()} left in budget")
    panel = ctx.get_panel()
    settings = _settings_from(ctx, args)
    out = []
    for leg in legs:
        ctx.simulations_used += 1
        d = diagnose_component(leg, panel, (), (), settings)
        out.append({"leg": leg, "keep": d.get("keep"), "reason": d.get("reason"),
                    "sharpe": _r(d.get("sharpe")), "fitness": _r(d.get("fitness")),
                    "turnover_pct": _r(d.get("turnover_pct")), "curve": d.get("curve"),
                    "error": d.get("error")})
    return {"components": out, "simulations_left": ctx.budget_left()}


def t_suggest_fixes(ctx, args):
    """Rule-based optimizer: diagnose failing gates and propose targeted rewrites."""
    from lucid_alpha.engine.fastexpr import parse, to_expr, WQError
    from lucid_alpha.research.agents import Optimizer
    run_id = args.get("run_id")
    if run_id:
        rep = ctx.reps.get(run_id)
        expr = ctx.expr_by_run.get(run_id)
        if rep is None:
            raise ToolError(f"run {run_id} was not simulated in this session; "
                            "pass 'expression' instead")
    else:
        expr = _expr_arg(args)
        _, rep = _simulate(ctx, expr, args, label="suggest_fixes")
    if rep.get("error"):
        return {"expression": expr, "fixes": [], "note": f"expression errors: {rep['error']}"}
    try:
        node = parse(expr)
    except WQError as exc:
        raise ToolError(str(exc))
    opt = Optimizer("agent", "Optimizer", "generic")
    fixes = []
    seen = set()
    for f in opt._fix_candidates(rep, node):
        e = to_expr(f["node"])
        if e in seen or e == expr:
            continue
        seen.add(e)
        fixes.append({"expression": e, "action": f["action"], "diagnosis": f["diagnosis"],
                      "hypothesis": f["hypothesis"]})
    limit = int(args.get("limit", 6) or 6)
    from lucid_alpha.engine.simulator import failed_criteria
    return {"expression": expr, "failed": failed_criteria(rep), "fixes": fixes[:limit],
            "simulations_left": ctx.budget_left()}


def _load_summary(ctx, run_id):
    if not isinstance(run_id, str) or not run_id or "/" in run_id or "\\" in run_id or ".." in run_id:
        raise ToolError("invalid run_id")
    d = Path(ctx.runs_dir) / run_id
    if not (d / "summary.json").exists():
        raise ToolError(f"run {run_id} not found")
    summary = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    return summary, manifest


def t_list_runs(ctx, args):
    limit = max(1, min(int(args.get("limit", 20) or 20), 100))
    root = Path(ctx.runs_dir)
    out = []
    if root.exists():
        for d in sorted(root.iterdir(), reverse=True):
            m = d / "manifest.json"
            if not m.exists():
                continue
            try:
                man = json.loads(m.read_text(encoding="utf-8"))
                summ = json.loads((d / "summary.json").read_text(encoding="utf-8"))
            except Exception:
                continue
            met = summ.get("metrics", {})
            out.append({"run_id": man.get("run_id", d.name), "status": man.get("status"),
                        "created_at": man.get("created_at"), "mode": man.get("mode"),
                        "sharpe": _r(met.get("sharpe")), "fitness": _r(met.get("fitness")),
                        "turnover_pct": _r(met.get("turnover_pct")),
                        "this_session": d.name in ctx.reps})
            if len(out) >= limit:
                break
    return {"runs": out}


def t_get_run(ctx, args):
    run_id = args.get("run_id")
    summary, manifest = _load_summary(ctx, run_id)
    out = {
        "run_id": run_id, "status": manifest.get("status"), "mode": manifest.get("mode"),
        "seed": manifest.get("seed"), "created_at": manifest.get("created_at"),
        "expression_hash": manifest.get("expression_hash"),
        "metrics": {k: _r(v) for k, v in summary.get("metrics", {}).items()},
        "gates": summary.get("criteria", {}),
        "yearly_sharpe": {str(y.get("year")): _r(y.get("sharpe"), 2) for y in summary.get("yearly", [])},
        "extra": summary.get("extra", {}),
        "dashboard": f"/reports/{run_id}/dashboard.html",
    }
    if run_id in ctx.expr_by_run:
        out["expression"] = ctx.expr_by_run[run_id]
    return out


def t_compare_runs(ctx, args):
    a, b = args.get("run_id_a"), args.get("run_id_b")
    sa, _ = _load_summary(ctx, a)
    sb, _ = _load_summary(ctx, b)
    rows = []
    for k in ("sharpe", "fitness", "turnover_pct", "returns_pct", "drawdown_pct",
              "margin_bps", "weight_concentration_pct"):
        va, vb = sa.get("metrics", {}).get(k), sb.get("metrics", {}).get(k)
        delta = _r(vb - va) if isinstance(va, (int, float)) and isinstance(vb, (int, float)) else None
        rows.append({"metric": k, "a": _r(va), "b": _r(vb), "delta_b_minus_a": delta})
    gates = {}
    for k in set(sa.get("criteria", {})) | set(sb.get("criteria", {})):
        gates[k] = {"a": sa.get("criteria", {}).get(k, {}).get("pass"),
                    "b": sb.get("criteria", {}).get(k, {}).get("pass")}
    return {"run_id_a": a, "run_id_b": b, "metrics": rows, "gates": gates}


def t_check_promotion(ctx, args):
    """Full promotion block (gates + DSR + expected-real) for a session run."""
    from lucid_alpha.stats import selection as sel
    from lucid_alpha.stats.calibration import expected_real_adjustment, family_of_expression
    run_id = args.get("run_id")
    rep = ctx.reps.get(run_id)
    if rep is None:
        raise ToolError("check_promotion needs a run_id simulated in this session "
                        "(the PnL series is kept in memory only)")
    expr = ctx.expr_by_run[run_id]
    eligible, info = sel.promotion_eligible(
        rep, sel.TrialRegistry(), scope="default",
        expect_real=expected_real_adjustment(family_of_expression(expr)))
    return {"run_id": run_id, "eligible": bool(eligible),
            "dsr": info.get("dsr"), "n_trials": info.get("n_trials"),
            "reasons": info.get("reasons", []), "expected_real": info.get("expected_real")}


# --------------------------------------------------------------------------
# registry
# --------------------------------------------------------------------------
_SETTINGS_PROPS = {
    "universe": {"type": "string", "enum": list(UNIVERSES)},
    "neutralization": {"type": "string", "enum": list(NEUTRALIZATIONS)},
    "truncation": {"type": "number", "description": "Max single-name weight, (0, 1]."},
    "decay": {"type": "integer", "description": "Linear decay window in days (>= 0)."},
}
_EXPR = {"type": "string", "description": "A FASTEXPR alpha expression, e.g. rank(ts_zscore(close, 120))."}


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_schema: dict
    fn: Callable
    simulates: bool = False  # consumes simulation budget

    def spec(self):
        return {"name": self.name, "description": self.description,
                "input_schema": self.input_schema}


def _schema(props=None, required=()):
    return {"type": "object", "properties": props or {}, "required": list(required),
            "additionalProperties": False}


TOOLS = [
    Tool("list_operators",
         "Search the FASTEXPR operator reference (signature + doc). Use before writing "
         "an expression with an operator you have not used yet.",
         _schema({"query": {"type": "string"}, "category": {"type": "string"}}),
         t_list_operators),
    Tool("list_fields",
         "List data fields available in the current dataset with their dimension class "
         "(CCY, COUNT, LESS), plus vector and group fields.",
         _schema({"query": {"type": "string"}}), t_list_fields),
    Tool("get_gate_thresholds",
         "Read the frozen promotion gates (Sharpe, Fitness, turnover band, weight "
         "concentration, self-correlation, sub-universe formula) and default settings.",
         _schema(), t_get_gate_thresholds),
    Tool("list_templates",
         "Return preset alpha templates with their economic hypotheses, as starting points.",
         _schema({"seed": {"type": "integer"}}), t_list_templates),
    Tool("validate_expression",
         "Parse an expression without simulating: syntax errors, unknown fields, AST size, "
         "dimensional warnings and whether its skeleton duplicates one already tried. Free; "
         "always validate before simulating.",
         _schema({"expression": _EXPR}, ["expression"]), t_validate_expression),
    Tool("simulate_alpha",
         "Backtest an expression through the full pipeline (universe, neutralization, decay, "
         "truncation, delay, PnL) and evaluate every promotion gate. Writes a run artifact "
         "and returns metrics, gate results, yearly Sharpe, DSR and expected-real metrics. "
         "Consumes one unit of the session's simulation budget and is logged as a trial.",
         _schema({"expression": _EXPR, "mode": {"type": "string", "enum": list(MODES)},
                  **_SETTINGS_PROPS}, ["expression"]),
         t_simulate_alpha, simulates=True),
    Tool("diagnose_components",
         "Split a combined expression (a+b, a-b, a*b) into legs and backtest each leg "
         "standalone: keep/discard verdict, Sharpe, curve shape. Uses one simulation per leg.",
         _schema({"expression": _EXPR, **_SETTINGS_PROPS}, ["expression"]),
         t_diagnose_components, simulates=True),
    Tool("suggest_fixes",
         "Run the rule-based optimizer: given a run_id from this session (free) or an "
         "expression (one simulation), list targeted rewrites for the failing gates, each "
         "with a diagnosis and hypothesis. Simulate the most promising one next.",
         _schema({"run_id": {"type": "string"}, "expression": _EXPR,
                  "limit": {"type": "integer"}, **_SETTINGS_PROPS}),
         t_suggest_fixes, simulates=True),
    Tool("check_promotion",
         "Apply the full promotion block to a run simulated in this session: gates, "
         "Deflated Sharpe with the logged trial count, and the expected-real check.",
         _schema({"run_id": {"type": "string"}}, ["run_id"]), t_check_promotion),
    Tool("list_runs", "List recent run artifacts with status and headline metrics.",
         _schema({"limit": {"type": "integer"}}), t_list_runs),
    Tool("get_run", "Load one run artifact's summary: metrics, gates, yearly Sharpe, extras.",
         _schema({"run_id": {"type": "string"}}, ["run_id"]), t_get_run),
    Tool("compare_runs", "Compare two run artifacts metric by metric and gate by gate.",
         _schema({"run_id_a": {"type": "string"}, "run_id_b": {"type": "string"}},
                 ["run_id_a", "run_id_b"]), t_compare_runs),
]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}


def tool_specs(names=None):
    return [t.spec() for t in TOOLS if names is None or t.name in names]


def _check_args(tool, args):
    if not isinstance(args, dict):
        raise ToolError("tool input must be a JSON object")
    props = tool.input_schema.get("properties", {})
    extra = set(args) - set(props)
    if extra:
        raise ToolError(f"unexpected argument(s): {sorted(extra)}")
    for r in tool.input_schema.get("required", []):
        if r not in args:
            raise ToolError(f"missing required argument '{r}'")


def call_tool(ctx, name, args):
    """Run a tool. Returns (ok, result_dict). Never raises for tool-level errors."""
    tool = TOOLS_BY_NAME.get(name)
    if tool is None:
        return False, {"error": f"unknown tool '{name}'"}
    try:
        _check_args(tool, args or {})
        return True, tool.fn(ctx, args or {})
    except ToolError as exc:
        return False, {"error": str(exc)}
    except Exception as exc:  # engine failure: surface it, let the agent recover
        return False, {"error": f"{type(exc).__name__}: {exc}"}


def summarize_result(name, ok, result):
    """One-line human summary for UI timelines."""
    if not ok:
        return f"error: {result.get('error')}"
    if name in ("simulate_alpha",):
        if result.get("error"):
            return f"expression error: {result['error']}"
        m = result.get("metrics", {})
        failed = result.get("failed") or []
        return (f"{result.get('status')} · Sharpe {m.get('sharpe')} · Fitness {m.get('fitness')} · "
                f"Turnover {m.get('turnover_pct')}%" + (f" · failed: {', '.join(failed)}" if failed else ""))
    if name == "validate_expression":
        if not result.get("valid"):
            return f"invalid: {result.get('error')}"
        w = result.get("dimension_warnings")
        return f"valid · {result.get('nodes')} nodes" + (f" · warnings: {w}" if w else "")
    if name == "suggest_fixes":
        return f"{len(result.get('fixes', []))} fixes for {result.get('failed')}"
    if name == "diagnose_components":
        return "; ".join(f"{c['leg'][:40]} → {'keep' if c.get('keep') else 'drop'}"
                         for c in result.get("components", []))
    if name == "check_promotion":
        return ("ELIGIBLE" if result.get("eligible") else "BLOCKED") + f" · DSR {result.get('dsr')}"
    if name == "list_runs":
        return f"{len(result.get('runs', []))} runs"
    if name == "list_operators":
        return f"{result.get('count')} operators"
    if name == "list_fields":
        return f"{len(result.get('matrix_fields', []))} fields"
    return "ok"
