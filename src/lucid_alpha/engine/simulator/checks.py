"""Diagnostic BRAIN-style checks (not gates)."""
import numpy as np
from lucid_alpha.core.config import (SimulationSettings, ExecutionSettings, DEFAULT_SETTINGS, DEFAULT_EXECUTION, CUTOFFS as _CFG_CUTOFFS,
                    get_cutoff, subuniverse_cutoff, UNIVERSES)

from .metrics import _metrics_from_weights
from .portfolio import _apply_delay, _apply_neutralization, _weights_from_signal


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
    Report-only: never part of `passed` (gate invariance). Limits come from
    the user's BRAIN runs (config.CUTOFFS brain_*, BRAIN_REGION_LIMITS).
    """
    a, b = gwin
    out = {}

    def _m(Wx, win):
        return _metrics_from_weights(Wx, R, book_size=book, floor=floor, annualization=ann, window=win)

    from lucid_alpha.core.config import brain_limit
    region = getattr(st, 'region', None)
    cs_ = brain_limit("sharpe", region, cutoffs)
    out['LOW_SHARPE'] = {'value': round(mg['sharpe'], 4), 'cutoff': cs_,
                         'pass': bool(mg['sharpe'] >= cs_),
                         'note': 'BRAIN account Sharpe limit; Lucid gate stays at sharpe_min'}
    cut2 = brain_limit("2y", region, cutoffs)
    m2 = _m(Wd, (max(a, b - 2 * 252), b))
    out['LOW_2Y_SHARPE'] = {'value': round(m2['sharpe'], 4), 'cutoff': cut2,
                            'n_days': m2['n_days'], 'pass': bool(m2['sharpe'] >= cut2)}
    cutl = brain_limit("ladder", region, cutoffs)
    rungs = []
    k = 1
    while b - k * 252 >= a and k <= 10:
        mk = _m(Wd, (b - k * 252, b))
        rungs.append({'years': k, 'sharpe': round(mk['sharpe'], 4), 'pass': bool(mk['sharpe'] >= cutl)})
        k += 1
    if not rungs:  # window shorter than one year: one rung over the window
        mk = _m(Wd, (a, b))
        rungs.append({'years': round((b - a) / 252.0, 2), 'sharpe': round(mk['sharpe'], 4),
                      'pass': bool(mk['sharpe'] >= cutl)})
    worst = min(rungs, key=lambda r: r['sharpe'])
    out['IS_LADDER_SHARPE'] = {'value': worst['sharpe'], 'cutoff': cutl, 'rungs': rungs,
                               'pass': all(r['pass'] for r in rungs)}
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
    ratio = brain_limit("robust_ratio", region, cutoffs)
    rs_cut = ratio * mg['sharpe']
    out['LOW_ROBUST_UNIVERSE_SHARPE'] = {'value': round(mr['sharpe'], 4), 'cutoff': round(rs_cut, 4),
                                         'rule': f'{ratio:g} x alpha Sharpe (BRAIN WITH_RATIO)',
                                         'pass': bool(mr['sharpe'] >= rs_cut)}
    rr_cut = ratio * mg['returns_pct']
    out['LOW_ROBUST_UNIVERSE_RETURNS'] = {'value': round(mr['returns_pct'], 4), 'cutoff': round(rr_cut, 4),
                                          'rule': f'{ratio:g} x alpha returns',
                                          'pass': bool(mr['returns_pct'] >= rr_cut)}
    out['_note'] = ("diagnostic only: never part of `passed`; limits from the user's BRAIN "
                    "log (account/tier specific, config.CUTOFFS brain_* + "
                    "BRAIN_REGION_LIMITS); robust universe here is a liquidity proxy")
    return out
