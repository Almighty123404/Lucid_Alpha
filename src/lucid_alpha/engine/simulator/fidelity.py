"""High-fidelity cost/capacity report and the capacity frontier."""
import numpy as np

from .metrics import _roll_std_plain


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
