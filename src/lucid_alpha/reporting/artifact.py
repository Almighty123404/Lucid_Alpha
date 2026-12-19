"""build_run_artifact() (writes reports/runs/<run_id>/), load_summary() and compare_runs()."""
import json
import os
import numpy as np

from .csv_export import write_drawdown_csv, write_equity_csv, write_exposures_csv, write_metrics_csv, write_periods_csv, write_yearly_csv
from .dashboard import _charts, _json_default, _wrap_chart, render_dashboard
from .manifest import ENGINE_VERSION, _manifest, _status, hash_expr, make_run_id, validate_manifest
from .report_html import render_report
from .series import build_series_arrays


# --------------------------------------------------------------------------
# Artifact builder (Phase 1+2 orchestration)
# --------------------------------------------------------------------------
def build_run_artifact(rep, expr, *, seed, mode, include_private=False,
                       extra=None, real_pairs=None, out_root="reports/runs",
                       panel=None):
    extra = extra or {}
    expr_hash = hash_expr(expr)
    base_id = make_run_id(expr_hash)
    os.makedirs(out_root, exist_ok=True)
    # Claim the run directory atomically: the same expression simulated twice
    # in one second (agents, batches, concurrent Studio jobs) must never
    # overwrite an existing immutable artifact. Collisions get a _2, _3 suffix.
    n = 1
    while True:
        run_id = base_id if n == 1 else f"{base_id}_{n}"
        run_dir = os.path.join(out_root, run_id)
        try:
            os.mkdir(run_dir)
            break
        except FileExistsError:
            n += 1

    manifest = _manifest(rep, expr, seed, mode, include_private, run_id)
    validate_manifest(manifest)

    summary = {
        "run_id": run_id,
        "metrics": rep.get("metrics", {}),
        "metrics_full": {k: v for k, v in (rep.get("metrics_full") or {}).items()
                         if isinstance(v, (int, float))},
        "gate_window": rep.get("gate_window"),
        "criteria": rep.get("criteria", {}),
        "passed": bool(rep.get("passed")),
        "status": _status(rep),
        "yearly": rep.get("yearly", []),
        "periods": rep.get("periods", {}),
        "subuniverse_cutoff": rep.get("subuniverse_cutoff"),
        "max_weight_date": rep.get("max_weight_date"),
        "max_weight_stock": rep.get("max_weight_stock"),
        "risk": rep.get("risk", {}),
        "high_fidelity": {k: v for k, v in (rep.get("high_fidelity") or {}).items()
                          if not k.startswith("_") and not isinstance(v, np.ndarray)},
        "extra": extra,
    }

    def w(name, obj):
        with open(os.path.join(run_dir, name), "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, default=_json_default)

    w("manifest.json", manifest)
    w("summary.json", summary)
    w("gates.json", rep.get("criteria", {}))
    w("provenance.json", {
        "git_sha": manifest["git_sha"], "dataset_id": manifest["dataset_id"],
        "expression_hash": expr_hash, "expression": expr if include_private else None,
        "settings": rep.get("settings", {}), "seed": seed, "mode": mode,
        "created_at": manifest["created_at"], "private_data": include_private,
        "status": manifest["status"], "engine_version": ENGINE_VERSION,
        "real_pairs": real_pairs,
    })

    # CSVs
    a = build_series_arrays(rep)
    write_metrics_csv(os.path.join(run_dir, "metrics.csv"), rep.get("metrics", {}))
    write_yearly_csv(os.path.join(run_dir, "yearly.csv"), rep.get("yearly", []))
    write_periods_csv(os.path.join(run_dir, "periods.csv"), rep.get("periods", {}))
    write_equity_csv(os.path.join(run_dir, "equity_curve.csv"), a)
    write_drawdown_csv(os.path.join(run_dir, "drawdown.csv"), a)
    write_exposures_csv(os.path.join(run_dir, "exposures.csv"), a)

    # charts + report
    os.makedirs(os.path.join(run_dir, "charts"), exist_ok=True)
    for name, svg in _charts(a).items():
        with open(os.path.join(run_dir, "charts", name + ".html"), "w", encoding="utf-8") as f:
            f.write(_wrap_chart(svg, name))
    render_report(run_dir, {**rep, "run_id": run_id}, extra=extra, real_pairs=real_pairs)
    render_dashboard(run_dir, {**rep, "run_id": run_id}, extra=extra, real_pairs=real_pairs)

    return run_dir, manifest


# --------------------------------------------------------------------------
# Compare (Phase 5)
# --------------------------------------------------------------------------
def load_summary(run_dir):
    with open(os.path.join(run_dir, "summary.json"), encoding="utf-8") as f:
        return json.load(f)


def compare_runs(run_a, run_b, out_root="reports/runs"):
    sa, sb = load_summary(run_a), load_summary(run_b)
    ma, mb = sa.get("metrics", {}), sb.get("metrics", {})
    keys = sorted(set(ma) | set(mb))
    rows = []
    for k in keys:
        va, vb = ma.get(k), mb.get(k)
        delta = ""
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
            delta = round(float(va) - float(vb), 4)
        rows.append({"metric": k, "a": va, "b": vb, "delta": delta})
    out = {"run_a": sa.get("run_id"), "run_b": sb.get("run_id"), "rows": rows}
    os.makedirs(out_root, exist_ok=True)
    path = os.path.join(out_root, f"{sa.get('run_id')}_vs_{sb.get('run_id')}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, default=_json_default)
    return out, path
