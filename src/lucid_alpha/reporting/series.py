"""Equity, drawdown, rolling Sharpe and exposure series derived from a simulation."""
import numpy as np


# --------------------------------------------------------------------------
# Series derivation (pure numpy; no engine dependency)
# --------------------------------------------------------------------------
def _cum(x):
    return np.cumsum(np.where(np.isfinite(x), x, 0.0))


def _drawdown_pct(cum, invested=None):
    """Underwater curve in % of invested capital (book/2), like metrics.drawdown_pct.

    The running peak starts at 0 so a first-day loss counts. Dividing by the
    peak of cumulative PnL (the old form) printed -200% early in a run.
    `invested=None` (old artifacts without a book) falls back to book = 1.
    """
    cum = np.asarray(cum, dtype=np.float64)
    if cum.size == 0:
        return cum
    peak = np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:]
    inv = 0.5 if not invested or invested <= 0 else float(invested)
    dd = (cum - peak) / inv * 100.0
    return np.where(np.isfinite(dd), dd, 0.0)


def _rolling_sharpe(pnl, window, ann=252.0):
    x = np.asarray(pnl, dtype=np.float64)
    T = len(x)
    out = np.full(T, np.nan)
    for t in range(window, T):
        w = x[t - window + 1:t + 1]
        sd = w.std()
        out[t] = float(w.mean() / sd * np.sqrt(ann)) if sd > 1e-12 else 0.0
    return out


def exposures_from_weights(Wd):
    Wd = np.asarray(Wd, dtype=np.float64)
    gross = np.abs(Wd).sum(1)
    longs = np.maximum(Wd, 0.0).sum(1)
    shorts = np.maximum(-Wd, 0.0).sum(1)
    net = Wd.sum(1)
    active = (np.abs(Wd) > 1e-12).sum(1)
    maxw = np.abs(Wd).max(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        conc = maxw / np.where(gross > 0, gross, 1.0)
    return gross, longs, shorts, net, active, maxw, np.where(np.isfinite(conc), conc, 0.0)


def build_series_arrays(rep):
    """Return a dict of aligned numpy arrays for the daily CSVs/charts."""
    r = rep.get("_report") or {}
    dates = [str(d) for d in r.get("dates", [])]
    Wd = np.asarray(r.get("weights", []), dtype=np.float64)
    raw = np.asarray(r.get("raw_pnl", rep.get("pnl", [])), dtype=np.float64)
    cost = np.asarray(r.get("cost_pnl", raw), dtype=np.float64)
    hf = None
    if isinstance(rep.get("high_fidelity"), dict):
        hf = np.asarray(rep["high_fidelity"].get("net_pnl"), dtype=np.float64)
        if hf.size == 0:
            hf = None
    turnover = np.asarray(r.get("turnover", []), dtype=np.float64)
    if Wd.size == 0 and raw.size:
        Wd = np.zeros((raw.size, 0))
    gross, longs, shorts, net, active, maxw, conc = exposures_from_weights(Wd) if Wd.size else (
        np.zeros(len(dates)),) * 7
    return {
        "dates": dates, "raw": raw, "cost": cost, "hf": hf, "turnover": turnover,
        "invested": (float(r["book"]) / 2.0) if r.get("book") else None,
        "gross": gross, "longs": longs, "shorts": shorts, "net": net,
        "active": active, "maxw": maxw, "conc": conc,
    }
