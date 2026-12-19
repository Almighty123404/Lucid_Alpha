"""PnL, Sharpe, turnover, fitness, period/yearly splits and self-correlation."""
import numpy as np


def _pnl_series(Wd, R):
    # INVARIANT (audit 2026-09-06, item 5): this returns a DAILY PnL series
    # (pnl[t] = day-t profit, pnl[0] = 0), NOT a cumulative curve. Self-corr
    # downstream must consume daily series only — never pass cumsum(pnl).
    # Enforced by construction (both producers below emit daily); there is no
    # robust runtime assert distinguishing daily vs cumulative, so this comment
    # plus the _rolling_self_corr note is the guard. See QuantML
    # wq-alpha-research skill README (daily-changes rule) and xiegengcai
    # DeepWiki self-corr (pnl-ffill-shift convention).
    #
    # RAW-vs-LOG decision (2026-09-06, Haugh notes Ex.1): day-t P&L as
    # sum(Wd[t-1]*R[t]) in SIMPLE returns is EXACT for a daily-rebalanced
    # book, not a Taylor approximation — the linear form L~=-V.w'X is exact
    # over one holding period by construction of the weights. Log returns
    # would be wrong here (log-portfolio-return is not linear in weights).
    # The approximation question only arises multi-period (see CAGR below)
    # and for large single-day moves (see validate_panel 1+r>0 guard).
    T = Wd.shape[0]
    pnl = np.zeros(T)
    pnl[1:] = (Wd[:-1] * R[1:]).sum(1)
    return pnl


def _sharpe(pnl, annualization=252.0):
    x = pnl[1:]
    sd = x.std()
    return float(x.mean() / sd * np.sqrt(annualization)) if sd > 1e-12 else 0.0


def _turnover_series(Wd):
    # Calibrated 2026-09-06 (Bug 1a): Brain reports gross traded weight
    # sum|dW| (E1 syn 33.14 vs real 33.33, 0.6% error); the 0.5 half-turnover
    # convention under-predicted by exactly 2x on price-only legs.
    return np.abs(np.diff(Wd, axis=0)).sum(1)


def _reporting_series(panel, Wd, raw_pnl, book, cost_bps):
    """Daily reporting series (artifact layer) — pure addition, never gates.

    Provides the time-aligned arrays the reporting module needs to render
    equity/drawdown/turnover/exposure charts without re-running the pipeline:
    dates, weights, daily turnover, raw PnL and the linear cost-lens PnL
    (raw minus daily turnover * book * cost_bps, matching metrics.cost_drag).
    """
    turns = np.concatenate([[0.0], _turnover_series(Wd)])
    cost = turns * book * (cost_bps / 1e4)
    return {
        'dates': [str(d) for d in panel.dates.astype('datetime64[D]')],
        'weights': Wd,
        'turnover': turns,
        'raw_pnl': raw_pnl,
        'cost_pnl': raw_pnl - cost,
        'book': float(book),
    }


def _roll_std_plain(x, w, min_obs=5):
    """NaN-aware rolling std for the High-Fidelity impact model (Phase 2).

    Falls back to 0.0 where fewer than min_obs valid obs (documented leniency:
    no impact charged where no volatility can be measured).
    """
    T, N = x.shape
    xm = np.where(np.isfinite(x), x, 0.0)
    x2 = xm * xm
    vm = np.isfinite(x).astype(np.float64)
    cx = np.vstack([np.zeros((1, N)), np.cumsum(xm, axis=0)])
    cx2 = np.vstack([np.zeros((1, N)), np.cumsum(x2, axis=0)])
    cv = np.vstack([np.zeros((1, N)), np.cumsum(vm, axis=0)])
    t = np.arange(T)
    lo = np.maximum(t + 1 - w, 0)
    C = cv[t + 1] - cv[lo]
    S = cx[t + 1] - cx[lo]
    S2 = cx2[t + 1] - cx2[lo]
    mean = np.where(C > 0, S / np.maximum(C, 1e-12), 0.0)
    var = np.maximum(S2 / np.maximum(C, 1e-12) - mean * mean, 0.0)
    return np.where(C >= min_obs, np.sqrt(var), 0.0)


def _fitness(sharpe, ret_ann, turnover, floor=0.125):
    return float(sharpe * np.sqrt(abs(ret_ann) / max(turnover, floor)))


def _live_start(Wd, a=0):
    """First PnL day >= max(a,1) on which a book is held (Wd[t-1] != 0).

    Audit P2: warm-up days (signal windows filling, delay) carry no position
    and used to enter Sharpe/returns/turnover as zero-PnL days, biasing all
    of them (e.g. 120 of 782 days for a 120-day window). Metrics now start
    at the first live day; later flat days (thin coverage) still count.
    Returns None when the window never holds a book.
    """
    T = Wd.shape[0]
    gross = np.abs(Wd).sum(axis=1)
    for t in range(max(int(a), 1), T):
        if gross[t - 1] > 1e-12:
            return t
    return None


def _metrics_from_weights(Wd, R, book_size=1.0, floor=0.125, annualization=252.0,
                          cost_bps=10.0, window=None):
    """Brain-convention metrics over PnL days [a, b) (default: all), starting
    at the first live day inside the window.

    Units (audit P1-1 / P2): returns, drawdown and the cost lens are all
    relative to the INVESTED capital (book/2, Sec 6 SOURCED); turnover stays
    a fraction of book per day (Brain gross convention).
    """
    pnl = _pnl_series(Wd, R)
    T = Wd.shape[0]
    a, b = (0, T) if window is None else (int(window[0]), int(window[1]))
    start = _live_start(Wd[:b], a)
    invested = book_size / 2.0  # Sec 6 SOURCED: invested == half of book
    if start is None or start >= b:
        x = np.zeros(0)
        turns_w = np.zeros(0)
        hold = Wd[max(a, 0):b]
        row0 = max(a, 0)
    else:
        x = pnl[start:b]
        turns_all = _turnover_series(Wd)  # element k = trade on day k+1
        # trades on days [start, b): elements start-1 .. b-2 (excludes the
        # one-off entry trade on day start-1)
        turns_w = turns_all[start - 1:b - 1]
        hold = Wd[start - 1:b - 1]  # positions earning PnL inside the window
        row0 = start - 1
    if len(x) > 1 and x.std() > 1e-12:
        sharpe = float(x.mean() / x.std() * np.sqrt(annualization))
    else:
        sharpe = 0.0
    turnover = float(turns_w.mean()) if len(turns_w) else 0.0
    ret_ann = float(x.mean() * annualization / invested) if (len(x) and invested > 0) else 0.0
    fitness = _fitness(sharpe, ret_ann, turnover, floor)
    # Raw-vs-log, multi-period leg (2026-09-06): ret_ann linearizes
    # (mean*252); geometric CAGR reported alongside (reporting only).
    rx = x / invested if invested > 0 else x * 0.0
    if len(rx) > 0 and bool((1.0 + rx > 0).all()):
        ret_geo = float(np.prod(1.0 + rx) ** (annualization / len(rx)) - 1.0)
    else:
        ret_geo = float('nan')  # a <=-100% day makes compounding undefined
    cum = np.cumsum(x)
    if len(cum):
        # Peak seeded at 0 so a loss from inception counts (audit P2).
        peak = np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:]
        dd = float((peak - cum).max() / invested * 100.0) if invested > 0 else 0.0
    else:
        dd = 0.0
    total_traded = float(turns_w.sum() * book_size)
    total_pnl = float(x.sum())
    margin_bps = float(total_pnl / total_traded * 1e4) if total_traded > 1e-12 else 0.0
    # Cost lens (reporting ONLY): daily traded notional = turnover*book, so
    # the drag on INVESTED capital is turnover*book/invested*bps per day
    # (audit P1-1: the old form divided by book and understated cost 2x).
    cost_drag = (float(turnover * (book_size / invested) * annualization * (cost_bps / 1e4) * 100.0)
                 if invested > 0 else 0.0)
    ret_net = float(ret_ann * 100.0 - cost_drag)
    aw = np.abs(hold) if hold.size else np.zeros((1, Wd.shape[1]))
    mi_local = np.unravel_index(np.argmax(aw), aw.shape)
    mi = (int(mi_local[0]) + (row0 if hold.size else 0), int(mi_local[1]))
    order = np.argsort(aw.ravel())[::-1]
    top = []
    for k in order[:3]:
        tt, nn = int(k // aw.shape[1]), int(k % aw.shape[1])
        if aw[tt, nn] <= 0:
            break
        top.append({'date_idx': tt + (row0 if hold.size else 0), 'stock': nn,
                    'weight_pct': round(float(aw[tt, nn]) / book_size * 100.0, 3)})
    gross = np.abs(hold).sum(axis=1) if hold.size else np.zeros(1)
    return {
        'pnl': pnl,
        'sharpe': sharpe,
        'fitness': fitness,
        'turnover_pct': turnover * 100.0,
        'returns_pct': ret_ann * 100.0,
        'returns_geo_pct': ret_geo * 100.0,
        'drawdown_pct': dd,
        'margin_bps': margin_bps,
        'weight_concentration_pct': float(aw[mi_local]) / book_size * 100.0,
        'max_weight_pos': mi,
        'top_weights': top,
        'cost_drag_pct': cost_drag,
        'returns_net_pct': ret_net,
        # Truncation clips without refilling (documented cap semantics), so
        # the book can run under-invested; report how much (audit P2).
        'gross_exposure_pct': float(gross.mean() / book_size * 100.0) if book_size else 0.0,
        'n_days': int(len(x)),
        'live_start_idx': int(start) if start is not None else None,
    }


def _period_splits(T):
    """IS / TEST / OS index windows (Sec 7 SOURCED, proportional fallback)."""
    if T >= 3 * 252:
        return {'IS': (0, T - 2 * 252), 'TEST': (T - 2 * 252, T - 252), 'OS': (T - 252, T)}
    i1, i2 = int(T * 0.6), int(T * 0.8)
    return {'IS': (0, i1), 'TEST': (i1, i2), 'OS': (i2, T)}


def _yearly(pnl, Wd, dates, book_size=1.0, floor=0.125, annualization=252.0):
    years = dates.astype('datetime64[Y]').astype(int) + 1970
    turns = np.concatenate([[0.0], _turnover_series(Wd)])
    start = _live_start(Wd)
    live = np.zeros(len(pnl), dtype=bool)
    if start is not None:
        live[start:] = True  # audit P2: no warm-up days in yearly stats
    out = []
    nuniv = Wd.shape[1]
    for y in sorted(set(years[1:].tolist())):
        idx = np.where((years == y) & live)[0]
        if len(idx) == 0:
            continue
        x = pnl[idx]
        sd = x.std()
        sharpe = float(x.mean() / sd * np.sqrt(annualization)) if sd > 1e-12 else 0.0
        tidx = idx[idx > start] if start is not None else idx
        turnover = float(turns[tidx].mean()) if len(tidx) else 0.0
        invested = book_size / 2.0
        ret = float(x.mean() * annualization / invested) if invested > 0 else 0.0
        longs, shorts = [], []
        for t in idx:
            if np.abs(Wd[t]).sum() <= 1e-12:
                continue  # holiday / thin day: no book, not thin coverage
            longs.append(int((Wd[t] > 0).sum()))
            shorts.append(int((Wd[t] < 0).sum()))
        out.append({
            'year': int(y),
            'sharpe': round(sharpe, 3),
            'fitness': round(_fitness(sharpe, ret, turnover, floor), 3),
            'turnover_pct': round(turnover * 100.0, 2),
            'returns_pct': round(ret * 100.0, 2),
            'mean_long': round(float(np.mean(longs)), 1) if longs else 0.0,
            'min_long': int(np.min(longs)) if longs else 0,
            'mean_short': round(float(np.mean(shorts)), 1) if shorts else 0.0,
            'min_short': int(np.min(shorts)) if shorts else 0,
            'thin_coverage': bool((np.min(longs) if longs else 0) < max(5, nuniv * 0.01)
                                  or (np.min(shorts) if shorts else 0) < max(5, nuniv * 0.01)),
        })
    return out


def _period_metrics(pnl, Wd, dates, book_size=1.0, floor=0.125, annualization=252.0,
                    R=None):
    """IS / TEST / OS splits (Sec 7 SOURCED windows, proportional fallback).

    Published structure: IS ~= 7y->2y ago, most recent year OS. Short panels
    fall back to 60/20/20. Same metric code as the headline (warm-up aware).
    """
    T = len(dates)
    out = {}
    for name, (a, b) in _period_splits(T).items():
        if b - a < 10:
            continue
        if R is not None:
            mm = _metrics_from_weights(Wd, R, book_size, floor, annualization, window=(a, b))
            sharpe, fit, to, ret = mm['sharpe'], mm['fitness'], mm['turnover_pct'] / 100.0, mm['returns_pct'] / 100.0
        else:  # legacy call without returns: PnL-only path
            sub = pnl[max(a, 1):b]
            sd = sub.std() if len(sub) > 1 else 0.0
            sharpe = float(sub.mean() / sd * np.sqrt(annualization)) if sd > 1e-12 else 0.0
            turns = _turnover_series(Wd[a:b])
            to = float(turns.mean()) if len(turns) else 0.0
            ret = float(sub.mean() * annualization / (book_size / 2.0)) if len(sub) else 0.0
            fit = _fitness(sharpe, ret, to, floor)
        out[name] = {'sharpe': round(sharpe, 3),
                     'fitness': round(fit, 3),
                     'turnover_pct': round(to * 100.0, 2),
                     'returns_pct': round(ret * 100.0, 2),
                     'n_days': int(b - a)}
    return out


def _safe_corr(a, b):
    if a.std() < 1e-12 or b.std() < 1e-12:
        return 0.0
    c = float(np.corrcoef(a, b)[0, 1])
    return c if np.isfinite(c) else 0.0


def _rolling_self_corr(pnl, rpnl, window_years=2, annualization=252.0):
    """Rolling-window correlation on daily PnL changes (Sec 7).

    Never on cumulative levels. Uses the intersection of overlapping periods
    and the trailing `window_years` window (or full overlap if shorter).

    INVARIANT (audit 2026-09-06, item 5): `pnl`/`rpnl` MUST be daily series
    as produced by _pnl_series (day-t profit per element). Correlating
    cumulative curves would inflate |corr| toward 1 via shared drift; every
    external reimplementation surveyed (xiegengcai DeepWiki ffill-shift,
    QuantML skill README) uses daily changes. Guarded by construction +
    this note; see _pnl_series invariant.
    """
    w = int(window_years * annualization)
    n = min(len(pnl), len(rpnl))
    if n < 10:
        return 0.0, n
    a, b = np.asarray(pnl[-n:], dtype=np.float64), np.asarray(rpnl[-n:], dtype=np.float64)
    # Audit P2: drop the joint warm-up (leading days where either series has
    # not started trading); shared zeros there inflate |corr|.
    nz_a = np.flatnonzero(a[1:] != 0.0)
    nz_b = np.flatnonzero(b[1:] != 0.0)
    if len(nz_a) and len(nz_b):
        s0 = 1 + max(int(nz_a[0]), int(nz_b[0]))
        a, b = a[s0 - 1:], b[s0 - 1:]
    if len(a) < 10:
        return 0.0, len(a)
    if len(a) > w:
        a, b = a[-w:], b[-w:]
    return _safe_corr(a[1:], b[1:]), len(a)
