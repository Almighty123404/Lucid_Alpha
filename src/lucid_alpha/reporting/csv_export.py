"""CSV writers for metrics, yearly/period tables, equity, drawdown and exposures."""
import numpy as np

from .series import _cum, _drawdown_pct


# --------------------------------------------------------------------------
# CSV writers
# --------------------------------------------------------------------------
def _write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        f.write(",".join(header) + "\n")
        for row in rows:
            f.write(",".join(_csv_cell(v) for v in row) + "\n")


def _csv_cell(v):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return ""
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, float):
        return f"{v:.6f}".rstrip("0").rstrip(".")
    return str(v)


def write_metrics_csv(path, metrics):
    _write_csv(path, list(metrics.keys()), [list(metrics.values())])


def write_yearly_csv(path, yearly):
    if not yearly:
        return
    keys = list(yearly[0].keys())
    _write_csv(path, keys, [[r.get(k, "") for k in keys] for r in yearly])


def write_periods_csv(path, periods):
    if not periods:
        return
    rows = []
    for name, m in periods.items():
        rows.append([name] + [m.get(k, "") for k in
                              ("sharpe", "fitness", "turnover_pct", "returns_pct", "n_days")])
    _write_csv(path, ["period", "sharpe", "fitness", "turnover_pct", "returns_pct", "n_days"], rows)


def write_equity_csv(path, a):
    raw_cum = _cum(a["raw"])
    cost_cum = _cum(a["cost"])
    dd = _drawdown_pct(raw_cum, a.get("invested"))
    _write_csv(path, ["date", "raw_pnl", "raw_equity", "cost_pnl", "cost_equity",
                      "drawdown_pct"],
               zip(a["dates"], a["raw"], raw_cum, a["cost"], cost_cum, dd))


def write_drawdown_csv(path, a):
    dd = _drawdown_pct(_cum(a["raw"]), a.get("invested"))
    _write_csv(path, ["date", "drawdown_pct"], zip(a["dates"], dd))


def write_exposures_csv(path, a):
    _write_csv(path, ["date", "gross", "long", "short", "net", "active_names",
                      "max_weight", "concentration"],
               zip(a["dates"], a["gross"], a["longs"], a["shorts"], a["net"],
                   a["active"], a["maxw"], a["conc"]))
