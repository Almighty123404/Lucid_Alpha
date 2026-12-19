"""Fastexp artifact-first CLI (python -m fastexp.cli).

Commands:
  simulate  --expr-file alpha.txt [--seed 11] [--dataset synthetic|real] [--mode fast_gate|high_fidelity]
            [--output reports/runs] [--include-private] [--verbose]
  batch     --input alphas.jsonl [--seed 11] [--output reports/runs] [--include-private]
  compare   --run-id A --run-id B [--output reports/runs]
  audit     --run-id A
  agent     --goal "..." [--persona researcher|optimizer|auditor|copilot] [--backend auto|anthropic|offline]
            [--expr EXPR] [--run-id ID] [--max-simulations 8] [--max-steps 12] [--json]
  report    [--output reports/runs] [--status PASS] [--family F] [--csv out.csv]

Machine-parseable plaintext summary by default; diagnostic detail behind --verbose.
"""
import argparse
import json
import os
import sys

from lucid_alpha.core.paths import RUNS_DIR
from lucid_alpha.data.data_gen import generate
from lucid_alpha.engine.simulator import simulate


def _build_panel(dataset, seed):
    if dataset == "real":
        from lucid_alpha.data.real_data import generate_real_panel
        return generate_real_panel(seed=seed, n_stocks=200)
    return generate(seed=seed, n_stocks=1000)


_UNSET_SETTINGS = object()


def _settings_dict(args):
    """Build an optional SimulationSettings dict from CLI flags (all optional).

    Returns None when no setting was supplied, so simulate() falls back to its
    defaults. This is a pure addition; the engine contract is unchanged.
    """
    d = {}
    if getattr(args, "universe", None):
        d["universe"] = args.universe
    if getattr(args, "neutralization", None):
        d["neutralization"] = args.neutralization
    if getattr(args, "truncation", None) is not None:
        d["truncation"] = float(args.truncation)
    if getattr(args, "decay", None) is not None:
        d["decay"] = int(args.decay)
    return d or None


def _extra(rep, expr):
    """DSR + expected-real debiased metrics for the executive screen."""
    out = {}
    try:
        from lucid_alpha.stats import selection as _sel
        from lucid_alpha.stats.calibration import expected_real_adjustment, family_of_expression
        dsid = rep.get("dataset_id", "")
        n = _sel.TrialRegistry().count(dsid, "default")
        if n >= 1:
            out["dsr"] = round(_sel.deflated_sharpe_ratio(list(rep.get("pnl", [])), n), 4)
            out["n_trials"] = n
        env = expected_real_adjustment(family_of_expression(expr))
        from lucid_alpha.stats.calibration import expected_real_metrics as _erm
        adj = _erm(rep.get("metrics", {}), env)
        out["expected_real_sharpe"] = adj.get("sharpe")
        out["expected_real_fitness"] = adj.get("fitness")
        out["expected_real_turnover"] = adj.get("turnover_pct")
    except Exception as exc:  # diagnostics must never block the run, but say so
        print(f"WARN: DSR/expected-real diagnostics unavailable: {exc!r}", file=sys.stderr)
    return out


RESULT_PREFIX = "RESULT_JSON "


def _status_word(rep):
    if rep.get("error"):
        return "ERROR"
    return "PASS" if rep.get("passed") else "FAIL"


def _emit_result(rep, run_dir, manifest):
    """One machine-readable line per run, parsed by the Web Studio.

    The Studio used to discover run ids by diffing the runs folder, which
    misattributes runs when jobs overlap; this line is the contract instead.
    """
    print(RESULT_PREFIX + json.dumps({
        "run_id": manifest["run_id"], "run_dir": str(run_dir),
        "status": manifest.get("status", _status_word(rep)),
        "unevaluated_gates": rep.get("unevaluated_gates", []),
    }), flush=True)


def _summary(rep, run_dir, extra=None, verbose=False):
    m = rep.get("metrics", {})
    crit = rep.get("criteria", {})
    print(f"RUN      : {rep.get('run_id','')}")
    print(f"DATASET  : {(rep.get('dataset_id') or '')[:8]}")
    print(f"MODE     : {rep.get('mode','')}")
    print(f"EXPR_HASH: {rep.get('expression_hash','')[:12]}")
    print("-" * 40)
    if rep.get("error"):
        print(f"ERROR    : {rep['error']}")
    else:
        def _mark(name):
            return "PASS" if crit.get(name, {}).get("pass") else "FAIL"
        print(f"Sharpe            : {m.get('sharpe',0):8.2f} | {_mark('sharpe')}")
        print(f"Fitness           : {m.get('fitness',0):8.2f} | {_mark('fitness')}")
        print(f"Turnover          : {m.get('turnover_pct',0):7.2f}%| {_mark('turnover')}")
        sub = crit.get('subuniverse_sharpe', {})
        print(f"Sub-universe      : {sub.get('value',0):8.2f} | {_mark('subuniverse_sharpe')}")
        sc = crit.get('self_correlation', {})
        if sc.get('evaluated', True):
            print(f"Self-correlation  : {sc.get('value',0):8.2f} | {_mark('self_correlation')}")
        else:
            print("Self-correlation  :      n/a | NOT EVALUATED (no reference pool)")
        if verbose and extra:
            for k, v in sorted(extra.items()):
                print(f"{k:<18}: {v}")
    print("-" * 40)
    print(f"DECISION : {_status_word(rep)}")
    print(f"REPORT   : {os.path.join(run_dir, 'report.html')}")


def _read_expression(args):
    if getattr(args, "expr", None) is not None:
        return args.expr.strip()
    path = getattr(args, "expr_file", None)
    if not path or not os.path.isfile(path):
        raise SystemExit(f"fastexp: expression file not found: {path!r}")
    with open(path, encoding="utf-8") as f:
        return f.read().strip()


def _reference_pool(args, panel, settings=_UNSET_SETTINGS):
    """Reference alphas for the self-correlation gate (skipped with --no-refs)."""
    if getattr(args, "no_refs", False):
        return []
    from lucid_alpha.engine.simulator import build_reference_pool
    if settings is _UNSET_SETTINGS:
        settings = _settings_dict(args)
    return build_reference_pool(panel, settings=settings, log_trials=False)


def _run_one(args, expr, panel, refs, settings=_UNSET_SETTINGS, labels=None):
    from lucid_alpha.reporting import build_run_artifact
    if settings is _UNSET_SETTINGS:
        settings = _settings_dict(args)
    try:
        rep = simulate(expr, panel, refs, (), settings=settings, mode=args.mode)
    except Exception as exc:
        # Unexpected engine failure (not an expression error): record it as an
        # ERROR run instead of losing it, so a batch never dies on one alpha.
        from lucid_alpha.engine.simulator import _coerce_settings
        try:
            st = _coerce_settings(settings).to_dict()
        except Exception:
            st = dict(settings or {})
        rep = {"expression": expr, "settings": st, "mode": args.mode,
               "dataset_id": getattr(panel, "dataset_id", "") or "",
               "error": f"{type(exc).__name__}: {exc}", "passed": False}
    if labels:
        rep["labels"] = labels
    extra = _extra(rep, expr)
    run_dir, manifest = build_run_artifact(rep, expr, seed=args.seed, mode=args.mode,
                                           include_private=args.include_private,
                                           extra=extra, out_root=args.output)
    rep.update(run_id=manifest["run_id"], expression_hash=manifest["expression_hash"])
    return rep, run_dir, manifest, extra


def cmd_simulate(args):
    expr = _read_expression(args)
    panel = _build_panel(args.dataset, args.seed)
    refs = _reference_pool(args, panel)
    rep, run_dir, manifest, extra = _run_one(args, expr, panel, refs)
    _summary(rep, run_dir, extra, verbose=getattr(args, "verbose", False))
    _emit_result(rep, run_dir, manifest)


_LINE_SETTING_KEYS = ("region", "universe", "delay", "decay", "truncation", "neutralization",
                      "pasteurization", "nanHandling", "unitHandling")


def _read_batch(path):
    """Parse a batch JSONL file into candidate dicts.

    Each line: {"expression"|"expr": ..., optional "name", "family",
    "hypothesis", and optional per-line settings either nested under
    "settings" or given as top-level keys (universe, decay, ...). Per-line
    settings override the batch-wide CLI flags.
    """
    cands = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError as exc:
                print(f"BATCH: skipping line {lineno}: invalid JSON ({exc})", file=sys.stderr)
                continue
            if not isinstance(rec, dict):
                print(f"BATCH: skipping line {lineno}: not a JSON object", file=sys.stderr)
                continue
            expr = rec.get("expression") or rec.get("expr")
            if not expr:
                continue
            st = dict(rec.get("settings") or {})
            st.update({k: rec[k] for k in _LINE_SETTING_KEYS if k in rec})
            labels = {k: rec[k] for k in ("name", "family", "hypothesis") if rec.get(k)}
            cands.append({"expr": expr, "settings": st, "labels": labels, "line": lineno})
    return cands


def _done_keys(out_root):
    """run_keys already present under out_root (for --resume)."""
    keys = set()
    if not os.path.isdir(out_root):
        return keys
    for d in os.listdir(out_root):
        mp = os.path.join(out_root, d, "manifest.json")
        try:
            with open(mp, encoding="utf-8") as f:
                m = json.load(f)
        except (OSError, ValueError):
            continue
        # PASS/FAIL/ERROR are deterministic for a fixed code revision; a
        # half-written folder has no usable manifest and is simply re-run.
        if m.get("run_key") and m.get("status") in ("PASS", "FAIL", "ERROR", "BLOCKED"):
            keys.add(m["run_key"])
    return keys


def cmd_batch(args):
    from lucid_alpha.reporting import run_key
    cands = _read_batch(args.input)
    if not cands:
        print(f"BATCH: 0 runs written to {args.output}")
        return
    # The panel depends only on dataset/seed, so build it once for the whole
    # batch (panel build dominates run time). Reference pools depend on the
    # settings, so they are cached per distinct settings.
    panel = _build_panel(args.dataset, args.seed)
    base = _settings_dict(args) or {}
    done = _done_keys(args.output) if getattr(args, "resume", False) else set()
    refs_cache = {}
    written = skipped = 0
    for c in cands:
        settings = {**base, **c["settings"]} or None
        key = run_key(c["expr"], settings, getattr(panel, "dataset_id", ""), args.mode)
        if key in done:
            skipped += 1
            print(f"SKIP     : line {c['line']} already done (run_key {key})")
            continue
        try:
            ref_key = json.dumps(settings or {}, sort_keys=True, default=str)
            if ref_key not in refs_cache:
                refs_cache[ref_key] = _reference_pool(args, panel, settings)
            refs = refs_cache[ref_key]
        except Exception as exc:  # invalid per-line settings, for example
            print(f"BATCH: line {c['line']}: reference pool failed ({exc}); running without refs",
                  file=sys.stderr)
            refs = []
        rep, run_dir, manifest, _ = _run_one(args, c["expr"], panel, refs,
                                             settings=settings, labels=c["labels"])
        done.add(key)
        written += 1
        name = c["labels"].get("name", "")
        print(f"RUN      : {manifest['run_id']} {manifest['status']} {name}".rstrip())
        _emit_result(rep, run_dir, manifest)
    msg = f"BATCH: {written} runs written to {args.output}"
    if skipped:
        msg += f" ({skipped} skipped as already done)"
    print(msg)


def cmd_report(args):
    """One table over every run under --output (like alpha_lab --report)."""
    rows = []
    root = args.output
    for d in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        run_dir = os.path.join(root, d)
        try:
            with open(os.path.join(run_dir, "manifest.json"), encoding="utf-8") as f:
                m = json.load(f)
            with open(os.path.join(run_dir, "summary.json"), encoding="utf-8") as f:
                s = json.load(f)
        except (OSError, ValueError):
            continue
        met = s.get("metrics", {}) or {}
        crit = s.get("criteria", {}) or {}
        st = m.get("simulation_settings") or m.get("settings") or {}
        fails = [k for k, v in crit.items() if not v.get("pass")]
        if m.get("unevaluated_gates"):
            fails += [f"{g}?" for g in m["unevaluated_gates"]]
        rows.append({
            "run_id": m.get("run_id", d), "status": m.get("status", ""),
            "name": (m.get("labels") or {}).get("name", ""),
            "family": (m.get("labels") or {}).get("family", ""),
            "universe": st.get("universe", ""), "decay": st.get("decay", ""),
            "neutralization": st.get("neutralization", ""), "mode": m.get("mode", ""),
            "sharpe": met.get("sharpe"), "fitness": met.get("fitness"),
            "turnover_pct": met.get("turnover_pct"), "fails": ",".join(fails),
        })
    if args.status:
        rows = [r for r in rows if r["status"] == args.status.upper()]
    if args.family:
        rows = [r for r in rows if r["family"] == args.family]
    rows.sort(key=lambda r: (r["family"], -(r["fitness"] if isinstance(r["fitness"], (int, float)) else -1e9)))
    cols = ["run_id", "status", "family", "name", "universe", "decay", "neutralization",
            "sharpe", "fitness", "turnover_pct", "fails"]
    widths = {c: max([len(c)] + [len("" if r[c] is None else str(r[c])) for r in rows]) for c in cols}
    print("  ".join(c.ljust(widths[c]) for c in cols))
    for r in rows:
        print("  ".join(("" if r[c] is None else str(r[c])).ljust(widths[c]) for c in cols))
    counts = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    print(f"\n{len(rows)} runs: " + ", ".join(f"{v} {k}" for k, v in sorted(counts.items())))
    if args.csv:
        import csv
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else cols)
            w.writeheader()
            w.writerows(rows)
        print(f"CSV      : {args.csv}")


def cmd_compare(args):
    from lucid_alpha.reporting import compare_runs
    out, path = compare_runs(args.run_id, args.run_id_b, out_root=args.output)
    for r in out["rows"]:
        print(f"{r['metric']:<18} {str(r['a']):>10} {str(r['b']):>10}  Δ={r['delta']}")
    print(f"COMPARE : {path}")


def cmd_audit(args):
    from lucid_alpha.reporting import validate_manifest, load_summary
    run_dir = args.run_id if os.path.isdir(args.run_id) else os.path.join(args.output, args.run_id)
    required = ["manifest.json", "summary.json", "metrics.csv", "yearly.csv",
                "periods.csv", "equity_curve.csv", "drawdown.csv", "exposures.csv",
                "gates.json", "provenance.json", "report.html", "dashboard.html"]
    missing = [r for r in required if not os.path.exists(os.path.join(run_dir, r))]
    with open(os.path.join(run_dir, "manifest.json"), encoding="utf-8") as f:
        manifest = json.load(f)
    validate_manifest(manifest)
    prov = json.load(open(os.path.join(run_dir, "provenance.json"), encoding="utf-8"))
    print(f"AUDIT    : {manifest['run_id']}")
    print(f"STATUS   : {manifest['status']}")
    print(f"FILES    : {len(required) - len(missing)}/{len(required)} present")
    if missing:
        print(f"MISSING  : {missing}")
    print(f"PRIVATE  : {'INCLUDED' if manifest['private_data'] else 'redacted (expression_hash only)'}")
    print(f"LEAK     : {'FAIL — raw expression in public artifact' if prov.get('expression') and not manifest['private_data'] else 'OK'}")
    print(f"VERDICT  : {'PASS' if not missing and (not prov.get('expression') or manifest['private_data']) else 'FAIL'}")


def _print_event(ev):
    t = ev["type"]
    if t == "assistant":
        print(f"\n{ev['text']}")
    elif t == "thinking":
        print(f"  (thinking) {ev['text'][:300]}")
    elif t == "tool_call":
        args = json.dumps(ev.get("input", {}))
        print(f"  -> {ev['name']} {args[:160]}")
    elif t == "tool_result":
        print(f"  <- {ev['name']}: {ev.get('summary', '')}")
    elif t == "run":
        print(f"  RUN {ev['run_id']} {ev['status']}")
    elif t == "error":
        print(f"ERROR: {ev['text']}")


def cmd_agent(args):
    from fastexp.agents import AgentSession
    settings = _settings_dict(args) or {}
    context = {}
    if args.expr:
        context["expression"] = args.expr
    if args.run_id:
        context["run_id"] = args.run_id
    goal = args.goal or ""
    if not goal and not context:
        raise SystemExit("agent: give --goal, --expr or --run-id")
    s = AgentSession(goal, args.persona, args.backend, max_steps=args.max_steps,
                     max_simulations=args.max_simulations, dataset=args.dataset,
                     seed=args.seed, mode=args.mode, settings=settings, context=context,
                     include_private=args.include_private, runs_dir=args.output,
                     persist=args.save_transcript)
    if not args.json:
        print(f"AGENT    : {s.persona.name} ({s.backend_kind})")
        s.subscribe(_print_event)
    s.run()
    s.close()
    if args.json:
        print(json.dumps(s.snapshot(), default=str, indent=2))
        return
    print("-" * 40)
    print(s.final_text or "")
    print("-" * 40)
    print(f"STATUS   : {s.status}")
    print(f"BEST     : {s.best.get('run_id') or '-'}")
    print(f"SIMS     : {s.ctx.simulations_used}/{s.ctx.max_simulations}")
    if s.status == "ERROR":
        raise SystemExit(1)


def main(argv=None):
    from lucid_alpha.core.settings import load_env
    load_env()
    p = argparse.ArgumentParser(prog="fastexp")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("simulate")
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--expr-file", default=None)
    g.add_argument("--expr", default=None)
    s.add_argument("--seed", type=int, default=11)
    s.add_argument("--dataset", default="synthetic", choices=["synthetic", "real"])
    s.add_argument("--mode", default="fast_gate", choices=["fast_gate", "high_fidelity"])
    s.add_argument("--universe", default=None, choices=["TOP3000", "TOP1000", "TOP500", "TOP200"])
    s.add_argument("--neutralization", default=None,
                   choices=["NONE", "MARKET", "SECTOR", "INDUSTRY", "SUBINDUSTRY", "COUNTRY", "EXCHANGE"])
    s.add_argument("--truncation", type=float, default=None)
    s.add_argument("--decay", type=int, default=None)
    s.add_argument("--output", default=str(RUNS_DIR))
    s.add_argument("--include-private", action="store_true")
    s.add_argument("--verbose", action="store_true")
    s.add_argument("--no-refs", action="store_true",
                   help="skip the reference pool (self-correlation gate is then NOT EVALUATED)")

    b = sub.add_parser("batch")
    b.add_argument("--input", required=True)
    b.add_argument("--seed", type=int, default=11)
    b.add_argument("--dataset", default="synthetic", choices=["synthetic", "real"])
    b.add_argument("--mode", default="fast_gate", choices=["fast_gate", "high_fidelity"])
    b.add_argument("--universe", default=None, choices=["TOP3000", "TOP1000", "TOP500", "TOP200"])
    b.add_argument("--neutralization", default=None,
                   choices=["NONE", "MARKET", "SECTOR", "INDUSTRY", "SUBINDUSTRY", "COUNTRY", "EXCHANGE"])
    b.add_argument("--truncation", type=float, default=None)
    b.add_argument("--decay", type=int, default=None)
    b.add_argument("--output", default=str(RUNS_DIR))
    b.add_argument("--include-private", action="store_true")
    b.add_argument("--verbose", action="store_true")
    b.add_argument("--no-refs", action="store_true",
                   help="skip the reference pool (self-correlation gate is then NOT EVALUATED)")

    b.add_argument("--resume", action="store_true",
                   help="skip lines whose run_key already has a finished run under --output")

    r = sub.add_parser("report")
    r.add_argument("--output", default=str(RUNS_DIR))
    r.add_argument("--status", default=None, help="only PASS / FAIL / ERROR runs")
    r.add_argument("--family", default=None)
    r.add_argument("--csv", default=None, help="also write the table to this CSV path")

    c = sub.add_parser("compare")
    c.add_argument("--run-id", required=True)
    c.add_argument("--run-id-b", required=True)
    c.add_argument("--output", default=str(RUNS_DIR))

    a = sub.add_parser("audit")
    a.add_argument("--run-id", required=True)
    a.add_argument("--output", default=str(RUNS_DIR))

    ag = sub.add_parser("agent", help="run an AI research agent over the pipeline")
    ag.add_argument("--goal", default="")
    ag.add_argument("--persona", default="researcher",
                    choices=["researcher", "optimizer", "auditor", "copilot"])
    ag.add_argument("--backend", default="auto", choices=["auto", "anthropic", "offline"])
    ag.add_argument("--expr", default=None, help="expression to start from (context)")
    ag.add_argument("--run-id", default=None, help="run to focus on (context)")
    ag.add_argument("--max-simulations", type=int, default=8)
    ag.add_argument("--max-steps", type=int, default=12)
    ag.add_argument("--seed", type=int, default=11)
    ag.add_argument("--dataset", default="synthetic", choices=["synthetic", "real"])
    ag.add_argument("--mode", default="fast_gate", choices=["fast_gate", "high_fidelity"])
    ag.add_argument("--universe", default=None, choices=["TOP3000", "TOP1000", "TOP500", "TOP200"])
    ag.add_argument("--neutralization", default=None,
                    choices=["NONE", "MARKET", "SECTOR", "INDUSTRY", "SUBINDUSTRY", "COUNTRY", "EXCHANGE"])
    ag.add_argument("--truncation", type=float, default=None)
    ag.add_argument("--decay", type=int, default=None)
    ag.add_argument("--output", default=str(RUNS_DIR))
    ag.add_argument("--include-private", action="store_true")
    ag.add_argument("--save-transcript", action="store_true",
                    help="write the event log to reports/agent_sessions/<id>.jsonl")
    ag.add_argument("--json", action="store_true", help="print the full session as JSON")

    args = p.parse_args(argv)
    {"simulate": cmd_simulate, "batch": cmd_batch,
     "compare": cmd_compare, "audit": cmd_audit, "agent": cmd_agent,
     "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
