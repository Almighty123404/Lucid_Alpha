"""WorldQuant Brain-compatible simulation pipeline (Build Spec Sec 5-7).

Ordered stages: parse/type-check -> evaluate -> universe/pasteurization ->
neutralization -> decay -> truncation -> delay -> book normalize -> PnL ->
metrics (Sec 6) + submission gates (Sec 7) + diagnostics (Sec 8).

Backwards-compatible entry point: simulate(expression, panel, refs, own_refs,
settings=None, cutoffs=None). settings=None uses DEFAULT_SETTINGS.
"""
import copy
import json
import warnings

import numpy as np

from fastexpr import parse, parse_program, eval_node, eval_program, Env, WQError
from config import (SimulationSettings, ExecutionSettings, DEFAULT_SETTINGS, DEFAULT_EXECUTION, CUTOFFS as _CFG_CUTOFFS,
                    get_cutoff, subuniverse_cutoff, UNIVERSES)

# NaN-heavy panels make NumPy emit RuntimeWarnings ("Mean of empty slice",
# divide-by-zero) by design. Silence only those; a blanket filter at import
# hid every warning in the whole process (deprecations included).
warnings.filterwarnings('ignore', category=RuntimeWarning)

# Legacy float map kept for `from simulator import CUTOFFS` consumers.
CUTOFFS = {k: v["value"] for k, v in _CFG_CUTOFFS.items()
           if isinstance(v, dict) and isinstance(v.get("value"), (int, float))}

MIN_NAMES = 5


def _coerce_settings(settings):
    if settings is None:
        return SimulationSettings()
    if isinstance(settings, SimulationSettings):
        return settings
    if isinstance(settings, dict):
        return SimulationSettings(**{k: v for k, v in settings.items()
                                     if k in SimulationSettings.FIELDS})
    raise ValueError(f"settings must be SimulationSettings/dict/None, got {type(settings)}")


def _shift_rows(W, k=1):
    out = np.zeros_like(W)
    if k < W.shape[0]:
        out[k:] = W[:-k]
    return out


# ---------------------------------------------------------------- stage 2-3
def _signal_from_expr(expr_str, panel, verify=True, cs_mask=None):
    """Evaluate the expression. cs_mask (T,N bool), when given, restricts
    every CROSS-SECTIONAL operator (rank, zscore, group_*, quantile, ...) to
    the point-in-time tradable universe, so out-of-universe and delisted
    names never enter a cross-section (audit P1-4; Brain semantics).
    Time-series operators still see each name's full history."""
    env = Env(panel, verify_units=verify, cs_mask=cs_mask)
    try:
        sig = eval_program(expr_str, env)
    except WQError:
        raise
    except Exception as e:
        raise WQError(str(e))
    if not (isinstance(sig, np.ndarray) and sig.ndim == 2):
        raise WQError("Expression does not produce a cross-sectional matrix")
    return np.where(np.isinf(sig), np.nan, sig).astype(np.float64)


def _universe_mask(panel, universe, window=252, min_obs=20):
    """Top-N by trailing average dollar volume, point-in-time (Sec 2.1, APPROX).

    Audit 2026-09-06 (item 13): membership for day t comes ONLY from data
    before t (trailing `window`-day mean adv20, or |close*volume|, ending at
    t-1; expanding mean while t < min_obs; day-0 snapshot at t=0). Replaces
    the static full-period-mean mask, which had lookahead bias (future
    liquidity selecting the past portfolio) and misclassified 13-18/500 names
    daily vs the point-in-time sort. Returns a (T, N) bool array; tiers with
    size >= N are all-eligible (TOP3000/TOP1000 are no-ops on N=1000 panels).
    Unknown names -> all eligible. Still APPROX (real membership = dated
    index constituents, not a liquidity sort).
    """
    T, N = panel.fields['returns'].shape
    size = UNIVERSES.get(str(universe).upper(), {}).get("size", N)
    if size is None or size >= N:
        return np.ones((T, N), dtype=bool)
    adv = panel.fields.get('adv20', None)
    if adv is None:
        dv = np.abs(panel.fields['close'] * panel.fields.get('volume', 1.0))
        liq = np.where(np.isfinite(dv), dv, np.nan)
    else:
        liq = np.where(np.isfinite(adv), adv, np.nan)
    # Phase 2: vectorized trailing means (cumsum) + Numba top-N kernel.
    # Same contract as the old per-day loop: t=0 uses the day-0 snapshot,
    # t<20 uses expanding mean, else trailing `window` ending t-1 (causal).
    filled = np.where(np.isfinite(liq), liq, 0.0)
    valid = np.isfinite(liq).astype(np.float64)
    cs = np.vstack([np.zeros((1, N)), np.cumsum(filled, axis=0)])
    cc = np.vstack([np.zeros((1, N)), np.cumsum(valid, axis=0)])
    t = np.arange(T)
    lo = np.maximum(t - window, 0)
    den = cc[t] - cc[lo]
    scores = np.where(den > 0, (cs[t] - cs[lo]) / np.maximum(den, 1e-12), np.nan)
    scores[0] = np.where(np.isfinite(liq[0]), liq[0], np.nan)
    for t in range(1, min(min_obs, T)):
        with np.errstate(invalid='ignore'):
            scores[t] = np.nanmean(liq[:t], axis=0)
    # Audit P1-3: a name with no liquidity print on the last known day
    # (t-1: delisted / halted / not yet listed) is not a candidate, however
    # liquid it was before; its trailing mean must not hold a top-N slot.
    scores[1:] = np.where(np.isfinite(liq[:-1]), scores[1:], np.nan)
    from kernels import topn_rows
    return topn_rows(scores, size)


def _eligibility_mask(panel):
    """Pasteurization proxy (Sec 2.6): tradable iff price + liquidity print.

    Requires finite close and finite adv20 (or dollar volume). Delisted /
    halted / insufficient-history names print NaN and are excluded.
    """
    close = panel.fields.get('close', None)
    adv = panel.fields.get('adv20', None)
    T, N = panel.fields['returns'].shape
    elig = np.ones((T, N), dtype=bool)
    if close is not None:
        elig &= np.isfinite(close)
    if adv is not None:
        elig &= np.isfinite(adv)
    else:
        vol = panel.fields.get('volume', None)
        if vol is not None and close is not None:
            elig &= np.isfinite(vol)
    return elig


# ---------------------------------------------------------------- stage 4-5
def _apply_neutralization(sig, panel, level):
    lvl = str(level).upper().replace('-', '')
    if lvl in ("NONE", ""):
        return sig
    if lvl == "MARKET":
        m = np.isfinite(sig)
        cnt = m.sum(1, keepdims=True)
        mean = np.where(m, sig, 0.0).sum(1, keepdims=True) / np.maximum(cnt, 1)
        return np.where(m, sig - mean, np.nan)
    key = {"SECTOR": "sector", "INDUSTRY": "industry",
           "SUBINDUSTRY": "subindustry", "COUNTRY": "country",
           "EXCHANGE": "exchange"}.get(lvl, None)
    groups = getattr(panel, 'groups', {}) or {}
    arr = None
    if key and key in groups:
        arr = np.asarray(groups[key])
    elif lvl == "SUBINDUSTRY" and "industry" in groups:
        arr = np.asarray(groups["industry"])  # fallback: no sub-industry map
    elif lvl in ("COUNTRY", "EXCHANGE") and "sector" in groups:
        arr = np.asarray(groups["sector"])  # fallback: synthetic has no country
    elif "sector" in groups:
        arr = np.asarray(groups["sector"])
    if arr is None:
        return _apply_neutralization(sig, panel, "MARKET")
    out = sig.copy()
    for val in np.unique(arr):
        cols = arr == val
        sub = out[:, cols]
        valid = np.isfinite(sub)
        cnt = valid.sum(1)
        ssum = np.where(valid, sub, 0.0).sum(1)
        mean = np.where(cnt > 0, ssum / np.maximum(cnt, 1), 0.0)
        out[:, cols] = sub - mean[:, None]
    return out


def _apply_decay(sig, n):
    """Global ts_decay_linear post-processing (Sec 2.3). n<=1 is a no-op."""
    if n is None or n <= 1:
        return sig
    # Audit Phase B4: closed-form triangular MA via cumsum (was a per-lag
    # Python loop). num[t] = Σ_{i<w} (w-i)·x[t-i] = w·S0 − S1 with rolling
    # sums S0 (of x) and S1 (of i·x); same NaN-aware zero-fill convention.
    # Verified vs loop form (max-abs-diff ~1e-11 floating-point, NaN-identical).
    w = int(n)
    T, N = sig.shape
    xm = np.where(np.isfinite(sig), sig, 0.0)
    vm = np.isfinite(sig).astype(np.float64)
    cx = np.vstack([np.zeros((1, N)), np.cumsum(xm, axis=0)])
    cv = np.vstack([np.zeros((1, N)), np.cumsum(vm, axis=0)])
    t = np.arange(T)
    cyx = np.vstack([np.zeros((1, N)), np.cumsum(t[:, None] * xm, axis=0)])
    cyv = np.vstack([np.zeros((1, N)), np.cumsum(t[:, None] * vm, axis=0)])
    lo = np.maximum(t + 1 - w, 0)
    S0x = cx[t + 1] - cx[lo]
    S0v = cv[t + 1] - cv[lo]
    S1x = t[:, None] * S0x - (cyx[t + 1] - cyx[lo])
    S1v = t[:, None] * S0v - (cyv[t + 1] - cyv[lo])
    num = w * S0x - S1x
    den = w * S0v - S1v
    out = np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)
    out[:w - 1] = np.nan
    return out


# ---------------------------------------------------------------- stage 6-9
def _weights_from_signal(sig, min_names=MIN_NAMES, book_size=1.0,
                         truncation=0.0, nan_handling="ON"):
    """Demean + scale to gross book, with plain-clip truncation (cap-strict).

    Audit 2026-09-06 (item 4): an earlier water-filling loop here was dead
    code (pre-clip guaranteed its re-check never triggered), so this is
    honestly a plain clip: capped names stay at +/-cap and the book runs
    under-invested rather than violating the cap. Deliberately NOT
    ffn-style redistribution (which refills the book but can cascade past
    the cap); matches documented truncation-as-cap semantics.
    """
    T, N = sig.shape
    # Audit Phase B4: vectorized in place (same semantics as the old per-day
    # loop; exact because thin-day handling is stateless since item 3 — no
    # prev-carry to serialize). Verified bit-identical vs loop form.
    # nan_handling=ON remains a documented no-op (group/CS mean imputation
    # ~= demean after centering); missing names get zero active weight.
    m = np.isfinite(sig)
    counts = m.sum(axis=1)
    ok = counts >= min_names
    x = np.where(m, sig, 0.0)
    means = np.where(counts > 0, x.sum(axis=1) / np.maximum(counts, 1), 0.0)
    xd = np.where(m, sig - means[:, None], 0.0)
    s = np.abs(xd).sum(axis=1)
    good = ok & (s >= 1e-12)
    W = np.where(good[:, None] & m, xd / np.maximum(s, 1e-12)[:, None] * book_size, 0.0)
    cap = abs(truncation) * book_size if truncation else 0.0
    if cap > 0:
        W = np.clip(W, -cap, cap)
    return W


def _apply_delay(W, delay):
    """Strict lag on the weight vector (Sec 2.2).

    Tradable weights Wd[t] = W[t-delay]. PnL matches Wd[t-1] against R[t],
    so delay=1 earns R[T+2] from signal T (execute T+1), delay=0 earns
    R[T+1] (execute at T close). Legacy behavior == delay 0 mechanics.
    """
    d = int(delay)
    if d <= 0:
        return W.copy()
    return _shift_rows(W, d)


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


def _high_fidelity_report(Wd, R, adv, exec_cfg, borrow_fee=None, book_size=1.0, annualization=252.0):
    """High-Fidelity execution lens (Phase 2, Agent 1 blueprint). DIAGNOSTIC
    ONLY — never enters gates until calibrated against real shortfall.

    Mechanics (all elementwise, vectorized): participation = |order|/ADV;
    FIFO back-of-queue proxy fill = min(1, max_participation/participation)
    (names with no liquidity print are unfillable unless the order is zero).
    Wd[0] is an explicitly inherited initial holding, so no initial order is
    generated; subsequent orders are target minus the effective position.
    Filled trades rebuild that effective position; costs = spread*urgency +
    commission (bps on filled notional) + Almgren-Chriss permanent
    (sqrt-law) + temporary (linear-in-rate) from 20d rolling sigma.
    Unfilled orders remain outstanding through the effective-position
    reconciliation on the next day; working-order persistence beyond that
    daily reconciliation is out of scope.
    """
    T, N = Wd.shape
    # Dollarize once: all participation/cost accounting runs in currency
    # against dollar ADV (audit: impact leg previously used book units while
    # participation used notional — dimensionally inconsistent). Turnover
    # reporting stays in weight units (divided back at the end).
    scale = (float(exec_cfg['portfolio_notional']) / book_size
             if exec_cfg.get('portfolio_notional') is not None else 1.0)
    Wd = Wd * scale
    notional = (float(exec_cfg['portfolio_notional'])
                if exec_cfg.get('portfolio_notional') is not None else book_size)
    target = Wd
    liquidity = (np.asarray(adv, dtype=np.float64)
                 if adv is not None else np.zeros_like(target))
    adv_ok = np.isfinite(liquidity) & (liquidity > 0)
    # Convention: the first target is the inherited starting position. This
    # preserves the initial target instead of silently dropping it.
    effective = np.zeros_like(target)
    effective[0] = target[0]
    order = np.zeros_like(target)
    dWf = np.zeros_like(target)
    fill = np.ones_like(target)
    for t in range(1, T):
        order[t] = target[t] - effective[t - 1]
        need_t = np.abs(order[t]) > 1e-12 * scale
        part_t = np.where(need_t & adv_ok[t],
                          np.abs(order[t]) / np.maximum(liquidity[t], 1e-12), 0.0)
        part_t = np.where(need_t & ~adv_ok[t], np.inf, part_t)
        fill[t] = np.where(
            need_t,
            np.minimum(1.0, float(exec_cfg["max_participation"])
                       / np.maximum(part_t, 1e-12)),
            1.0,
        )
        dWf[t] = order[t] * fill[t]
        effective[t] = effective[t - 1] + dWf[t]
    Wfd = effective
    need = np.abs(order) > 1e-12 * scale
    # Audit P2: impact sigma must be known BEFORE the day's trade: lag the
    # trailing 20d std by one day (it previously included day t's return).
    sigma = np.vstack([np.zeros((1, N)), _roll_std_plain(R, 20)[:-1]])
    pf = np.where(need & adv_ok, np.abs(dWf) / np.maximum(liquidity, 1e-12), 0.0)
    bps = (float(exec_cfg["spread_bps"]) * float(exec_cfg["urgency"])
           + float(exec_cfg["commission_bps"])) / 1e4
    imp = (float(exec_cfg["lambda_perm"]) * sigma * np.power(np.maximum(pf, 0.0), float(exec_cfg["alpha"]))
           + float(exec_cfg["eta_temp"]) * sigma * pf)
    cost_cell = np.abs(dWf) * (bps + imp)
    cost = cost_cell.sum(axis=1)
    gross = np.zeros(T)
    gross[1:] = (Wfd[:-1] * R[1:]).sum(axis=1)
    if borrow_fee is not None:
        bf = np.asarray(borrow_fee, dtype=np.float64)
        if bf.shape != Wd.shape:
            raise ValueError("borrow_fee must match weight shape")
        borrow = (np.maximum(-Wfd, 0.0) * np.maximum(bf, 0.0) / annualization).sum(axis=1)
    else:
        borrow = np.zeros(T)
    net = gross - cost - borrow
    sd = net[1:].std()
    sharpe = float(net[1:].mean() / sd * np.sqrt(annualization)) if sd > 1e-12 else 0.0
    to_f = float(np.abs(dWf[1:]).sum(axis=1).mean() / scale) if T > 1 else 0.0
    invested = notional / 2.0
    ret_ann = float(net[1:].mean() * annualization / invested) if invested > 0 else 0.0
    fit_floor = 0.125
    fitness = float(sharpe * np.sqrt(abs(ret_ann) / max(to_f, fit_floor)))
    intended = float(np.abs(order[1:]).sum())
    filled = float(np.abs(dWf[1:]).sum())
    fill_rate = min(max(filled / intended, 0.0), 1.0) if intended > 1e-12 else 1.0
    return {
        'net_sharpe': round(sharpe, 4),
        'net_fitness': round(fitness, 4),
        'net_returns_pct': round(ret_ann * 100.0, 4),
        'filled_turnover_pct': round(to_f * 100.0, 4),
        'fill_rate': round(fill_rate, 4),
        'capped_cell_frac': round(float(((fill < 1.0 - 1e-9) & need).sum() / max(need.sum(), 1)), 4),
        'shortfall_frac': round(max(0.0, 1.0 - fill_rate), 4),
        'realized_cost_bps': round(float(cost[1:].sum() / filled * 1e4), 4) if filled > 1e-12 else 0.0,
        'borrow_cost_bps': round(float(borrow[1:].sum() / filled * 1e4), 4) if filled > 1e-12 else 0.0,
        # Daily diagnostic series (reporting only; never gates). Series are
        # dollar-denominated when portfolio_notional is set, else book-fraction.
        'gross_pnl': gross,
        'net_pnl': net,
        'units_note': (None if exec_cfg.get('portfolio_notional') is not None else
                       "portfolio_notional unset: positions are book fractions while ADV is "
                       "in currency, so participation and impact are ~0; set "
                       "portfolio_notional for a meaningful capacity/impact read"),
    }


def capacity_frontier(Wd, R, adv, exec_cfg, borrow_fee=None, book_size=1.0,
                      annualization=252.0, hurdle=1.0, n_grid=24,
                      lo=1.0, hi=1e12, min_fill_rate=0.5):
    """Sampled feasible frontier for HF net Sharpe and fill-rate constraints.

    The bridge between daily alpha economics and LOB execution physics:
    gross scales linearly in notional while sqrt-law impact + participation
    caps scale superlinearly. This uses a log-grid scan only; it does not
    assume monotonicity or use bisection. Feasibility requires net Sharpe >=
    hurdle and fill_rate >= min_fill_rate. All HF machinery (fills, spread,
    impact, borrow) is reused verbatim.
    DIAGNOSTIC-ONLY — never enters gates.
    Returns a sampled feasible frontier, not an exact crossing. Each curve
    entry is (notional, net_sharpe, fill_rate).
    """
    lo, hi, hurdle = float(lo), float(hi), float(hurdle)
    if not np.isfinite(lo) or not np.isfinite(hi) or not np.isfinite(hurdle):
        raise ValueError("capacity grid lo, hi, and hurdle must be finite")
    if lo <= 0 or hi <= lo:
        raise ValueError("capacity grid requires 0 < lo < hi")
    try:
        n_grid_value = float(n_grid)
    except (TypeError, ValueError):
        raise ValueError("n_grid must be an integer >= 2")
    if (isinstance(n_grid, bool) or not np.isfinite(n_grid_value)
            or not n_grid_value.is_integer() or n_grid_value < 2):
        raise ValueError("n_grid must be an integer >= 2")
    n_grid = int(n_grid_value)
    min_fill_rate = float(min_fill_rate)
    if not np.isfinite(min_fill_rate):
        raise ValueError("min_fill_rate must be finite")
    if not 0.0 < min_fill_rate <= 1.0:
        raise ValueError("min_fill_rate must be in (0,1]")
    grid = [lo * (hi / lo) ** (k / (n_grid - 1)) for k in range(n_grid)]
    curve = []
    for n_ in grid:
        cfg = dict(exec_cfg)
        cfg['portfolio_notional'] = float(n_)
        rep = _high_fidelity_report(Wd, R, adv, cfg, borrow_fee=borrow_fee,
                                    book_size=book_size, annualization=annualization)
        curve.append((float(n_), rep['net_sharpe'], rep['fill_rate']))
    feasible = [n_ for n_, s_, f_ in curve if s_ >= hurdle and f_ >= min_fill_rate]
    if not feasible:
        return {'feasible': False, 'capacity_notional': None, 'net_sharpe_at_capacity': None,
                'hurdle': hurdle, 'min_fill_rate': min_fill_rate,
                'curve': [(round(n_, 2), s_, f_) for n_, s_, f_ in curve],
                'note': 'sampled feasible frontier; hurdle unmet on sampled grid'}
    cap = max(feasible)
    s_cap = next(s_ for n_, s_, _ in curve if n_ == cap)
    return {'feasible': True, 'capacity_notional': round(float(cap), 2),
            'net_sharpe_at_capacity': s_cap,
            'hurdle': hurdle, 'min_fill_rate': min_fill_rate,
            'curve': [(round(n_, 2), s_, f_) for n_, s_, f_ in curve],
            'note': 'sampled feasible frontier; capacity is the largest feasible grid point, not an exact crossing'}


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


def _brain_checks(sig, W, Wd, R, panel, cs_mask, st, gwin, mg, book, floor, ann, cutoffs):
    """BRAIN-style submission-check DIAGNOSTICS on the gate window.

    LOW_2Y_SHARPE        Sharpe of the last 2 years (504 days) of the window.
    IS_LADDER_SHARPE     Sharpe of the trailing 1y, 2y, ... rungs ending at
                         the window end; every rung must clear the cutoff.
    LOW_RETURNS          annualized returns on invested capital.
    LOW_ROBUST_UNIVERSE_SHARPE / _RETURNS
                         the same signal re-weighted on a point-in-time
                         "robust" universe (most liquid third of the names
                         tradable that day), market-neutral, same delay.
    Report-only: never part of `passed` (gate invariance). Thresholds are
    APPROX config values (see config.CUTOFFS brain_*).
    """
    a, b = gwin
    out = {}

    def _m(Wx, win):
        return _metrics_from_weights(Wx, R, book_size=book, floor=floor, annualization=ann, window=win)

    cut2 = get_cutoff("brain_2y_sharpe_min", cutoffs)
    m2 = _m(Wd, (max(a, b - 2 * 252), b))
    out['LOW_2Y_SHARPE'] = {'value': round(m2['sharpe'], 4), 'cutoff': cut2,
                            'n_days': m2['n_days'],
                            'pass': None if cut2 is None else bool(m2['sharpe'] >= cut2)}
    cutl = get_cutoff("brain_ladder_sharpe_min", cutoffs)
    rungs = []
    k = 1
    while b - k * 252 >= a and k <= 10:
        mk = _m(Wd, (b - k * 252, b))
        rungs.append({'years': k, 'sharpe': round(mk['sharpe'], 4),
                      'pass': None if cutl is None else bool(mk['sharpe'] >= cutl)})
        k += 1
    if not rungs:  # window shorter than one year: one rung over the window
        mk = _m(Wd, (a, b))
        rungs.append({'years': round((b - a) / 252.0, 2), 'sharpe': round(mk['sharpe'], 4),
                      'pass': None if cutl is None else bool(mk['sharpe'] >= cutl)})
    worst = min(rungs, key=lambda r: r['sharpe'])
    out['IS_LADDER_SHARPE'] = {'value': worst['sharpe'], 'cutoff': cutl, 'rungs': rungs,
                               'pass': None if cutl is None else all(r['pass'] for r in rungs)}
    cutr = get_cutoff("brain_returns_min_pct", cutoffs)
    out['LOW_RETURNS'] = {'value': round(mg['returns_pct'], 4), 'cutoff': cutr,
                          'pass': None if cutr is None else bool(mg['returns_pct'] >= cutr)}
    # robust universe: most liquid fraction of each day's tradable names
    frac = get_cutoff("brain_robust_universe_frac", cutoffs) or (1.0 / 3.0)
    adv = panel.fields.get('adv20')
    liq = adv if adv is not None else np.abs(panel.fields['close'] * panel.fields.get('volume', 1.0))
    liq_prev = np.vstack([np.full((1, liq.shape[1]), np.nan), liq[:-1]])  # known at t
    rob = np.zeros_like(cs_mask)
    for t in range(cs_mask.shape[0]):
        ok = cs_mask[t] & np.isfinite(liq_prev[t])
        n_ok = int(ok.sum())
        if n_ok == 0:
            continue
        keep = max(1, int(round(n_ok * frac)))
        idx = np.flatnonzero(ok)
        top = idx[np.argsort(-liq_prev[t, idx], kind='stable')[:keep]]
        rob[t, top] = True
    sig_r = np.where(rob, sig, np.nan)
    sig_r = _apply_neutralization(sig_r, panel, "MARKET")
    Wr = _weights_from_signal(sig_r, book_size=book, truncation=st.truncation,
                              nan_handling=st.nanHandling)
    mr = _m(_apply_delay(Wr, st.delay), gwin)
    alpha_n = float((W[a:b] != 0).sum(axis=1)[np.abs(W[a:b]).sum(axis=1) > 0].mean()) if (np.abs(W[a:b]).sum(axis=1) > 0).any() else 1.0
    rob_n = float((Wr[a:b] != 0).sum(axis=1)[np.abs(Wr[a:b]).sum(axis=1) > 0].mean()) if (np.abs(Wr[a:b]).sum(axis=1) > 0).any() else 0.0
    cut_rs = subuniverse_cutoff(rob_n, alpha_size=max(alpha_n, 1.0), alpha_sharpe=mg['sharpe'])
    out['LOW_ROBUST_UNIVERSE_SHARPE'] = {'value': round(mr['sharpe'], 4), 'cutoff': round(cut_rs, 4),
                                         'rule': '0.75*sqrt(robust/alpha)*alpha_Sharpe (APPROX, S1 form)',
                                         'robust_names': round(rob_n, 1),
                                         'pass': bool(mr['sharpe'] > cut_rs)}
    cutrr = get_cutoff("brain_robust_returns_min_pct", cutoffs)
    out['LOW_ROBUST_UNIVERSE_RETURNS'] = {'value': round(mr['returns_pct'], 4), 'cutoff': cutrr,
                                          'pass': None if cutrr is None else bool(mr['returns_pct'] >= cutrr)}
    out['_note'] = ("diagnostic only: never part of `passed`; thresholds are APPROX "
                    "(config.CUTOFFS brain_*), calibrate from real BRAIN check output")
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


def _log_trial(rep, expr_str, st, sharpe, fitness, passed):
    """Append this trial to the lineage registry (backs N_trials / DSR).

    Stores the expression's SHA-256, never its text (public artifacts are
    hash-only). A failed write is recorded on the report instead of being
    swallowed, because promotion silently depends on this log.
    """
    import hashlib
    import selection as _sel
    if not _sel.AUTO_LOG:
        return
    try:
        ok = _sel.TrialRegistry().log(
            "sha256:" + hashlib.sha256(str(expr_str).encode("utf-8")).hexdigest(),
            rep['dataset_id'], st.to_dict(), sharpe, fitness, passed)
    except Exception as exc:
        ok = False
        rep['trial_log_error'] = f"{type(exc).__name__}: {exc}"
    rep['trial_logged'] = bool(ok)
    if not ok and 'trial_log_error' not in rep:
        rep['trial_log_error'] = "trial registry write failed (see log)"


# ---------------------------------------------------------------- entry point
def simulate(expr_str, panel, refs=(), own_refs=(), settings=None, cutoffs=None,
             mode="fast_gate", exec_settings=None, gate_period="IS"):
    """Brain-shaped contract: simulate(expression, settings) -> results (Sec 9).

    `panel` carries market data; `settings` is a SimulationSettings/dict.
    `cutoffs` optionally overrides gate thresholds.
    `mode` selects the execution back-end (Phase 2 dual-mode): "fast_gate"
    runs the frozen Brain-proxy math (bit-parity target across upgrades);
    "high_fidelity" additionally computes fills + AC impact + spread costs as
    a DIAGNOSTIC-ONLY lens (rep['high_fidelity']) that never enters gates.
    `exec_settings` is an ExecutionSettings/dict for High-Fidelity mode.
    `gate_period` (audit P0-3): "IS" (default) evaluates every gate on the
    in-sample window only, so the TEST/OS years stay untouched by gating and
    by any optimizer that iterates on `passed`; "FULL" restores the legacy
    full-sample gate. Headline `metrics` stay full-sample for reporting;
    `gate_metrics` holds the numbers the criteria used.
    """
    st = _coerce_settings(settings)
    from data_gen import validate_panel_provenance
    validate_panel_provenance(panel)
    rep = {'expression': expr_str, 'settings': st.to_dict()}
    rep['dataset_id'] = getattr(panel, 'dataset_id', '') or ''
    rep['trial_logged'] = False
    if str(mode) not in ("fast_gate", "high_fidelity"):
        raise ValueError(f"mode must be fast_gate|high_fidelity, got {mode!r}")
    rep['mode'] = str(mode)
    exec_cfg = dict(DEFAULT_EXECUTION)
    if str(mode) == "high_fidelity" and exec_settings is not None:
        supplied = (exec_settings.to_dict() if hasattr(exec_settings, 'to_dict')
                    else dict(exec_settings))
        exec_cfg.update(ExecutionSettings(**supplied).to_dict())
    if str(gate_period).upper() not in ("IS", "FULL"):
        raise ValueError(f"gate_period must be IS|FULL, got {gate_period!r}")
    verify = str(st.unitHandling).upper() == "VERIFY"
    # stage 3 (computed BEFORE evaluation, audit P1-4): point-in-time
    # universe + pasteurization define each day's cross-section.
    umask = _universe_mask(panel, st.universe)
    cs_mask = umask.copy()
    if str(st.pasteurization).upper() == "ON":
        cs_mask &= _eligibility_mask(panel)
    try:
        sig = _signal_from_expr(expr_str, panel, verify=verify, cs_mask=cs_mask)
    except WQError as e:
        rep.update(error=str(e), passed=False)
        # Errored trials still count toward N_trials (excluding them would
        # understate N and inflate DSR — the documented abuse mode).
        if rep['dataset_id']:
            _log_trial(rep, expr_str, st, 0.0, 0.0, False)
        return rep

    R = panel.fields['returns']
    book = float(get_cutoff("book_size", cutoffs))
    floor = float(get_cutoff("fitness_turnover_floor", cutoffs))
    ann = float(get_cutoff("annualization", cutoffs))

    # stage 3: universe + pasteurization (umask is (T, N) point-in-time)
    sig[~cs_mask] = np.nan

    # stages 4-5. Decay mixes days with different coverage, which breaks
    # group neutrality; re-neutralize the decayed signal (idempotent when
    # coverage is stable) so the traded book is neutral (audit P2).
    sig = _apply_neutralization(sig, panel, st.neutralization)
    sig = _apply_decay(sig, st.decay)
    if st.decay and st.decay > 1:
        sig = _apply_neutralization(sig, panel, st.neutralization)

    # stages 6-9
    W = _weights_from_signal(sig, book_size=book, truncation=st.truncation,
                             nan_handling=st.nanHandling)
    Wd = _apply_delay(W, st.delay)
    cost_bps = float(get_cutoff("cost_bps", cutoffs))
    m = _metrics_from_weights(Wd, R, book_size=book, floor=floor, annualization=ann,
                              cost_bps=cost_bps)
    T_all = Wd.shape[0]
    gwin = _period_splits(T_all)['IS'] if str(gate_period).upper() == "IS" else (0, T_all)
    mg = (m if gwin == (0, T_all) else
          _metrics_from_weights(Wd, R, book_size=book, floor=floor, annualization=ann,
                                cost_bps=cost_bps, window=gwin))

    # sub-universe check (S1 method, audit 2026-09-06 item 1): pasteurize the
    # full-pipeline signal down to sub-universe names, MARKET-neutralize,
    # rescale to book via the standard weight fn, PnL vs sub-universe returns.
    # (Replaces re-running the full pipeline with its own neutralization on
    # restricted columns.) Cutoff is S1-relative: scales with candidate Sharpe.
    subcols = np.asarray(panel.subuniverse, dtype=bool)
    if subcols.shape[0] != sig.shape[1]:
        subcols = np.ones(sig.shape[1], dtype=bool)
    sig_sub = sig.copy()
    sig_sub[:, ~subcols] = np.nan
    sig_sub = _apply_neutralization(sig_sub, panel, "MARKET")
    Wsub = _weights_from_signal(sig_sub, book_size=book,
                                truncation=st.truncation, nan_handling=st.nanHandling)
    Wsub_d = _apply_delay(Wsub, st.delay)
    subsh = _metrics_from_weights(Wsub_d, R, book_size=book, floor=floor,
                                  annualization=ann, window=gwin)['sharpe']
    # Audit P1-2: sizes are the ACTUAL traded breadth (mean daily names with
    # a position in the gate window), not the nominal tier size (3000 for
    # TOP3000 on a 300-name panel made the cutoff ~3x too lenient).
    _a0, _b0 = gwin
    _live = np.abs(W[_a0:_b0]).sum(axis=1) > 1e-12
    _alpha_n = float((W[_a0:_b0][_live] != 0).sum(axis=1).mean()) if _live.any() else float(sig.shape[1])
    _live_s = np.abs(Wsub[_a0:_b0]).sum(axis=1) > 1e-12
    _sub_n = float((Wsub[_a0:_b0][_live_s] != 0).sum(axis=1).mean()) if _live_s.any() else float(subcols.sum())
    sub_cut = subuniverse_cutoff(_sub_n, alpha_size=max(_alpha_n, 1.0),
                                 alpha_sharpe=mg['sharpe'], overrides=cutoffs)

    # self-correlation (audit 2026-09-06 item 8): gate on rolling 4Y window on
    # daily changes vs reference pool (S1 official-doc scrape + DeepWiki +
    # skill README outrank the older 2Y seminar-notes value); 2Y reported as
    # transition info only. Item 9: escape must beat EVERY ref above cutoff.
    allrefs = [(r['name'], r['pnl'], r['sharpe']) for r in refs]
    allrefs += [(f"{r.get('team', 'own')}:{r['name']}", r['pnl'], r['sharpe']) for r in own_refs]
    maxcorr4, best4, best4_n = 0.0, None, 0
    maxcorr2, best2, best2_n = 0.0, None, 0
    _gb = gwin[1]
    _cand = m['pnl'][:_gb]
    _trim = lambda r: np.asarray(r)[:_gb] if len(r) == len(m['pnl']) else np.asarray(r)
    for name, rpnl, rsh in allrefs:
        c4, n4 = _rolling_self_corr(_cand, _trim(rpnl), 4.0, ann)
        c2, n2 = _rolling_self_corr(_cand, _trim(rpnl), 2.0, ann)
        if abs(c4) > maxcorr4:
            maxcorr4, best4, best4_n = abs(c4), (name, rsh, c4), n4
        if abs(c2) > maxcorr2:
            maxcorr2, best2, best2_n = abs(c2), (name, rsh, c2), n2

    corr_max = float(get_cutoff("self_corr_max", cutoffs))
    improve = float(get_cutoff("corr_sharpe_improve", cutoffs))
    corr_pass = True
    corr_detail = None
    if best4 is not None and maxcorr4 >= corr_max:
        blockers = []
        for name, rpnl, rsh in allrefs:
            c4, n4 = _rolling_self_corr(_cand, _trim(rpnl), 4.0, ann)
            if abs(c4) >= corr_max:
                ratio = (mg['sharpe'] / rsh) if rsh else 0.0
                ok = bool(mg['sharpe'] >= improve * rsh)
                blockers.append({'ref': name, 'ref_sharpe': round(float(rsh), 4),
                                 'corr': round(float(c4), 4), 'ratio': round(float(ratio), 4),
                                 'pass': ok, 'window_days': int(n4)})
                corr_pass = corr_pass and ok
        corr_detail = {'required_ratio': improve, 'window': '4Y',
                       'candidate_sharpe': round(float(mg['sharpe']), 4),
                       'blockers': blockers}

    mi = mg['max_weight_pos']
    maxw = mg['weight_concentration_pct']
    maxw_date = str(panel.dates[mi[0]])
    t = mg['turnover_pct'] / 100.0
    sharpe_min = float(get_cutoff("sharpe_min", cutoffs))
    fitness_min = float(get_cutoff("fitness_min", cutoffs))
    to_min = float(get_cutoff("turnover_min", cutoffs))
    to_max = float(get_cutoff("turnover_max", cutoffs))
    conc_max = float(get_cutoff("weight_conc_max", cutoffs))

    criteria = {
        'sharpe': {'value': round(mg['sharpe'], 4), 'requirement': f"> {sharpe_min}", 'pass': bool(mg['sharpe'] > sharpe_min)},
        'fitness': {'value': round(mg['fitness'], 4), 'requirement': f"> {fitness_min}", 'pass': bool(mg['fitness'] > fitness_min)},
        'turnover': {'value': round(mg['turnover_pct'], 2), 'requirement': f"{to_min * 100:.0f}%-{to_max * 100:.0f}%", 'pass': bool(to_min <= t <= to_max)},
        'weight_concentration': {'value': round(maxw, 2), 'requirement': f"<= {conc_max * 100:.0f}%", 'pass': bool(maxw / 100.0 <= conc_max)},
        'subuniverse_sharpe': {'value': round(subsh, 4), 'requirement': f"> {round(sub_cut, 4)} (0.75*sqrt(sub/alpha)*alpha_Sharpe)", 'pass': bool(subsh > sub_cut)},
        'self_correlation': {'value': round(maxcorr4, 4), 'requirement': f"< {corr_max} (4Y) or Sharpe >= {improve:.2f}x EVERY correlated ref", 'pass': bool(corr_pass),
                             'evaluated': bool(allrefs)},
    }
    # Without any reference PnL the self-correlation gate cannot be computed;
    # say so explicitly instead of reporting a silent pass.
    rep['unevaluated_gates'] = [] if allrefs else ['self_correlation']
    if not allrefs:
        criteria['self_correlation']['requirement'] = "NOT EVALUATED (no reference pool supplied)"
    if best4 is not None:
        rep['top_corr_ref'] = best4[0]
        rep['top_corr_ref_sharpe'] = round(float(best4[1]), 4)
        rep['top_corr_signed'] = round(float(best4[2]), 4)
        rep['top_corr_window_days'] = int(best4_n)
        rep['top_corr_window'] = '4Y'
    if best2 is not None:
        rep['self_corr_2y'] = round(maxcorr2, 4)
        rep['self_corr_2y_ref'] = best2[0]
        rep['self_corr_2y_signed'] = round(float(best2[2]), 4)
    if corr_detail is not None:
        rep['self_corr_detail'] = corr_detail

    top_w = []
    for tw in mg['top_weights']:
        top_w.append({'date': str(panel.dates[tw['date_idx']]), 'stock': tw['stock'],
                      'weight_pct': tw['weight_pct']})

    rep.update({
        # Decision metrics = the gate window (IS by default, like Brain's
        # headline IS stats). Optimizers, agents and GP read `metrics`, so
        # TEST/OS stay out of every selection loop (audit P0-3).
        # Full-sample numbers remain available as `metrics_full`.
        'metrics': {k: round(v, 4) for k, v in mg.items()
                    if isinstance(v, float)},
        'metrics_full': {k: round(v, 4) for k, v in m.items()
                         if isinstance(v, float)},
        'yearly_gate': _yearly(m['pnl'][:gwin[1]], Wd[:gwin[1]], panel.dates[:gwin[1]],
                               book, floor, ann),
        'criteria': criteria,
        'yearly': _yearly(m['pnl'], Wd, panel.dates, book, floor, ann),
        'periods': _period_metrics(m['pnl'], Wd, panel.dates, book, floor, ann, R=R),
        'gate_window': {'period': str(gate_period).upper(),
                        'start': str(panel.dates[gwin[0]]),
                        'end': str(panel.dates[gwin[1] - 1]),
                        'n_days': int(gwin[1] - gwin[0])},
        'gate_metrics': {k: round(v, 4) for k, v in mg.items()
                         if isinstance(v, float)},
        'subuniverse_cutoff': round(sub_cut, 4),
        'max_weight_date': maxw_date,
        'max_weight_stock': mi[1],
        'max_weight_dates': top_w,
        'passed': bool(all(c['pass'] for c in criteria.values())),
        'pnl': m['pnl'],
        '_report': _reporting_series(panel, Wd, m['pnl'], book, cost_bps),
    })
    try:
        rep['brain_checks'] = _brain_checks(sig, W, Wd, R, panel, cs_mask, st, gwin, mg,
                                            book, floor, ann, cutoffs)
    except Exception as e:  # diagnostics must never break a simulation
        rep['brain_checks'] = {'_error': f"{type(e).__name__}: {e}"}
    caveats = getattr(panel, 'data_caveats', None)
    if caveats:
        rep['data_caveats'] = list(caveats)
    # Core Operational Invariant 2 — STRICT LINEAGE: log this completed trial
    # (error trials were already logged above; log here exactly once).
    dsid = rep['dataset_id']
    if dsid and not rep['trial_logged']:
        _log_trial(rep, expr_str, st, mg['sharpe'], mg['fitness'], rep['passed'])
    # Phase 2 dual-mode: High-Fidelity lens shares the Fast-Gate front-end
    # (same Wd order intent) and adds fills + impact + spread diagnostics.
    # Diagnostic-only: criteria/gates above are untouched in both modes.
    if str(mode) == "high_fidelity":
        rep['high_fidelity'] = _high_fidelity_report(
            Wd, R, panel.fields.get('adv20', None), exec_cfg,
            borrow_fee=panel.fields.get('borrow_fee'),
            book_size=book, annualization=ann)
        rep['exec_settings'] = {k: exec_cfg[k] for k in sorted(exec_cfg)}
    # Risk lens (Haugh Ch.2): VaR/ES reporting next to Sharpe metrics.
    # Diagnostic-only like the cost lens — never enters gates/fitness.
    try:
        import risk as _risk
        rr = _risk.risk_report(m['pnl'])
        _cond = _risk.conditional_risk(m['pnl'])
        _ok = np.isfinite(_cond['t_es'])
        rr['cond_t_es_latest'] = float(_cond['t_es'][_ok][-1]) if _ok.any() else float('nan')
        rr['cond_hist_es_latest'] = float(_cond['hist_es'][_ok][-1]) if _ok.any() else float('nan')
        rr['exceedance'] = _risk.exceedance_backtest(m['pnl'], _cond['hist_var'])
        rep['risk'] = rr
    except Exception as exc:  # diagnostic-only lens: never fails the run
        rep['risk_error'] = f"{type(exc).__name__}: {exc}"
    return rep


def failed_criteria(rep):
    if rep.get('error'):
        return ['parse_error']
    return [k for k, v in rep['criteria'].items() if not v['pass']]


# Default reference pool for the self-correlation gate. Shared by run.py, the
# CLI, the SDK and the Studio so every entry point evaluates the same gate.
DEFAULT_REF_EXPRS = [
    ("ref_mom60", "ts_mean(returns, 60)"),
    ("ref_rev5", "-ts_zscore(returns, 5)"),
    ("ref_quality", "rank(ts_backfill(ebitda, 63) / ts_backfill(assets, 63))"),
    ("ref_volume_spike", "rank(volume / ts_mean(volume, 20))"),
    ("ref_mom120", "ts_zscore(close, 120)"),
    ("ref_lowvol", "-rank(ts_std_dev(returns, 20))"),
    ("ref_asset_turnover", "rank(ts_backfill(sales, 63) / ts_backfill(assets, 63))"),
    ("ref_highvol", "rank(ts_std_dev(returns, 20))"),
]


def build_reference_pool(panel, named_exprs=None, settings=None, log_trials=True):
    """Simulate the reference alphas once and return their PnL pool.

    log_trials=True keeps the historical behaviour (run.py / competition).
    User-facing entry points pass False so that loading the fixed reference
    pool for every single run does not add 8 trials to N_trials each time.
    """
    if named_exprs is None:
        named_exprs = DEFAULT_REF_EXPRS
    if log_trials:
        return _build_reference_pool(panel, named_exprs, settings)
    import selection as _sel
    prev, _sel.AUTO_LOG = _sel.AUTO_LOG, False
    try:
        return _build_reference_pool(panel, named_exprs, settings)
    finally:
        _sel.AUTO_LOG = prev


def _build_reference_pool(panel, named_exprs, settings=None):
    pool = []
    for name, expr in named_exprs:
        try:
            rep = simulate(expr, panel, (), (), settings=settings)
            if rep.get('error'):
                continue
            pool.append({'name': name, 'expr': expr, 'pnl': rep['pnl'],
                         'sharpe': rep['metrics']['sharpe']})
        except WQError:
            continue
    return pool


def save_report(rep, path):
    slim = {k: v for k, v in rep.items() if k != 'pnl' and not str(k).startswith('_')}
    with open(path, 'w') as f:
        json.dump(slim, f, indent=2, default=str)


def save_json(obj, path):
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2, default=str)
