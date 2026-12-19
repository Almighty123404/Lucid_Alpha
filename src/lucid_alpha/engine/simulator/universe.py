"""Settings coercion, signal evaluation and the universe/eligibility masks."""
import numpy as np
from lucid_alpha.engine.fastexpr import parse, parse_program, eval_node, eval_program, Env, WQError
from lucid_alpha.core.config import (SimulationSettings, ExecutionSettings, DEFAULT_SETTINGS, DEFAULT_EXECUTION, CUTOFFS as _CFG_CUTOFFS,
                    get_cutoff, subuniverse_cutoff, UNIVERSES)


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
    from lucid_alpha.engine.kernels import topn_rows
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
