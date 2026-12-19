"""Signal-shaping transforms: trade_when, hump, truncate."""
import numpy as np

from .evaluator import GroupVal, VectorVal, _arity, _need_matrix, _register
from .nodes import WQError


@_register('trade_when')
def _op_trade_when(name, node, env, args, ev):
    # trade_when(condition, alpha, exit): sticky position.
    # Keeps previous alpha while condition is false, takes new alpha
    # when condition is true, closes (NaN) when exit > 0.
    # exit=-1 (or any value <= 0) disables the exit leg.
    _arity(name, ev, 3)
    cond, alpha, ext = ev
    if isinstance(cond, (GroupVal, VectorVal)) or isinstance(alpha, (GroupVal, VectorVal)):
        raise WQError(f"Incompatible unit for input of '{name}', expected Unit[Matrix]")
    # Determine shape
    ref = None
    for v in (cond, alpha, ext):
        if isinstance(v, np.ndarray) and v.ndim == 2:
            ref = v
            break
    if ref is None:
        return float(ext) if isinstance(ext, (int, float)) else ext
    T, N = ref.shape

    def _as_mat(v):
        if isinstance(v, np.ndarray) and v.ndim == 2:
            return v.astype(np.float64, copy=False)
        if isinstance(v, (int, float)):
            return np.full((T, N), float(v))
        if isinstance(v, GroupVal) or isinstance(v, VectorVal):
            raise WQError(f"Incompatible unit for input of '{name}', expected Unit[Matrix]")
        return np.full((T, N), float(v))

    cm = _as_mat(cond)
    am = _as_mat(alpha)
    em = _as_mat(ext)
    cb = np.isfinite(cm) & (cm != 0)
    ex = np.isfinite(em) & (em > 0)
    out = np.full((T, N), np.nan)
    pos = np.full(N, np.nan)
    for t in range(T):
        ex_t = ex[t]
        cb_t = cb[t]
        a_t = am[t]
        # exit first: close position
        pos[ex_t] = np.nan
        # enter/update where condition true
        upd = cb_t & ~ex_t
        pos[upd] = a_t[upd]
        out[t] = pos
    return out


@_register('hump')
def _op_hump(name, node, env, args, ev):
    # hump(x, h): suppress rebalances smaller than h (fraction of book).
    # w_t = w_{t-1} if |x_t - w_{t-1}| <= h else x_t. booksize is 1
    # after the simulator's sum|w|=1 normalization, so threshold = h.
    _arity(name, ev, 1, 2)
    x = _need_matrix(ev[0], name, env)
    h = float(ev[1]) if len(ev) >= 2 else 0.01
    T, N = x.shape
    out = np.full_like(x, np.nan)
    pos = np.full(N, np.nan)
    for t in range(T):
        xt = x[t]
        finite = np.isfinite(xt)
        # Audit P2: the operator runs BEFORE the simulator's book
        # normalization, so express h as a fraction of today's gross
        # signal (sum|x|), not raw signal units.
        gross_t = float(np.abs(xt[finite]).sum()) if finite.any() else 0.0
        no_pos = ~np.isfinite(pos)
        # first valid observation seeds the position
        seed = finite & no_pos
        pos[seed] = xt[seed]
        # update only when the move is large enough
        carry = np.isfinite(pos) & finite & ~seed
        move = np.full(N, np.nan)
        move[carry] = np.abs(xt[carry] - pos[carry])
        big = carry & (move > h * gross_t)
        pos[big] = xt[big]
        # NaN in x -> keep previous pos (acts as backfill); if no
        # previous pos, stays NaN
        out[t] = pos
    return out


@_register('truncate')
def _op_truncate(name, node, env, args, ev):
    # truncate(x, m): cap signal to [-m, m] elementwise.
    # Used as truncate(rank(signal), 0.05) to bound single-name
    # influence before the simulator's demean/scale step.
    _arity(name, ev, 1, 2)
    x = _need_matrix(ev[0], name, env)
    m = float(ev[1]) if len(ev) >= 2 else 0.05
    m = abs(m)
    return np.where(np.isfinite(x), np.clip(x, -m, m), np.nan)
