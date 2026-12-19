"""Group and neutralization operators."""
import numpy as np

from .evaluator import GroupVal, _arity, _cs, _group_apply, _need_group, _need_matrix, _register
from .nodes import WQError
from .primitives import _avg_rank0, _group_neutralize


@_register('group_neutralize')
def _op_group_neutralize(name, node, env, args, ev):
    _arity(name, ev, 2)
    x = _cs(_need_matrix(ev[0], name, env), env)
    g = _need_group(ev[1], name, env)
    if g is None:
        return np.full_like(x, np.nan, dtype=np.float64)
    return _group_neutralize(x, g)


@_register('vector_neut', 'group_vector_neut')
def _op_vector_neut(name, node, env, args, ev):
    # Sec 2.5: project alpha orthogonal to a risk-factor vector, per day
    # (vector_neut) or per group-day (group_vector_neut) — not group-demean.
    _arity(name, ev, 2, 3)
    x = _cs(_need_matrix(ev[0], name, env), env)
    f = _need_matrix(ev[1], name, env)
    if name == 'vector_neut':
        out = np.full_like(x, np.nan)
        for t in range(x.shape[0]):
            xv, fv = x[t], f[t]
            m = np.isfinite(xv) & np.isfinite(fv)
            if m.sum() < 2:
                continue
            ff = float((fv[m] ** 2).sum())
            beta = float((xv[m] * fv[m]).sum() / ff) if ff > 1e-12 else 0.0
            row = np.full(x.shape[1], np.nan)
            row[m] = xv[m] - beta * fv[m]
            out[t] = row
        return out
    g = ev[2] if len(ev) >= 3 else None
    if g is None:
        raise WQError(f"Incompatible unit for input of '{name}', expected Unit[Group]")
    garr = g.arr if isinstance(g, GroupVal) else _need_matrix(g, name, env)
    def _gvneut(row, mask, t, cols):
        xv = x[t, cols][mask]
        fv = f[t, cols][mask]
        ok = np.isfinite(xv) & np.isfinite(fv)
        res = np.full_like(row, np.nan)
        if ok.sum() < 2:
            res[mask] = xv
            return res
        ff = float((fv[ok] ** 2).sum())
        beta = float((xv[ok] * fv[ok]).sum() / ff) if ff > 1e-12 else 0.0
        full = np.full_like(row, np.nan)
        full[mask] = xv - beta * fv
        return full
    # group-wise projection reusing _group_apply plumbing
    out = np.full_like(x, np.nan)
    import numpy as _np
    if isinstance(g, GroupVal):
        for val in _np.unique(g.arr):
            cols = g.arr == val
            for t in range(x.shape[0]):
                row = x[t, cols]
                mask = _np.isfinite(row) & _np.isfinite(f[t, cols])
                if mask.sum() == 0:
                    continue
                xv = row[mask]
                fv = f[t, cols][mask]
                ff = float((fv ** 2).sum())
                beta = float((xv * fv).sum() / ff) if ff > 1e-12 else 0.0
                sl = _np.full_like(row, _np.nan)
                sl[mask] = xv - beta * fv
                out[t, cols] = sl
        return out
    # Dynamic (T,N) group ids, e.g. bucket(): project per group-day.
    # Audit P1-9: this path used to return x unchanged (_gvneut unused).
    garr = np.asarray(garr, dtype=np.float64)
    for t in range(x.shape[0]):
        grow = garr[t]
        for val in np.unique(grow[np.isfinite(grow)]):
            cols = grow == val
            xv = x[t, cols]
            fv = f[t, cols]
            ok = np.isfinite(xv) & np.isfinite(fv)
            if not ok.any():
                continue
            ff = float((fv[ok] ** 2).sum())
            beta = float((xv[ok] * fv[ok]).sum() / ff) if ff > 1e-12 else 0.0
            sl = np.full(xv.shape, np.nan)
            sl[ok] = xv[ok] - beta * fv[ok]
            out[t, cols] = sl
    return out


# ---- Batch 1: group ----
@_register('group_rank', 'group_zscore', 'group_scale', 'group_mean', 'group_backfill')
def _op_group_rank(name, node, env, args, ev):
    if name == 'group_backfill':
        # group_backfill(x, group, d, std=4): a NaN cell is filled with the
        # winsorized (mean +/- std*sd) mean of the same group's non-NaN
        # values over the last d days, t-d+1..t (Brain semantics). Audit
        # P2: the old version ignored d and used the same-day group mean.
        _arity(name, ev, 3, 4)
        x = _cs(_need_matrix(ev[0], name, env), env)
        w = int(ev[2]) if isinstance(ev[2], (int, float)) and int(ev[2]) >= 1 else 20
        kstd = float(ev[3]) if len(ev) >= 4 else 4.0
        g = ev[1]
        T_, N_ = x.shape
        if isinstance(g, GroupVal):
            gm = np.broadcast_to(np.asarray(g.arr, dtype=np.float64), (T_, N_))
        else:
            gm = _need_matrix(g, name, env)
        out = x.copy()
        for t in range(T_):
            miss = ~np.isfinite(x[t]) & np.isfinite(gm[t])
            if not miss.any():
                continue
            lo = max(0, t - w + 1)
            for val in np.unique(gm[t][miss]):
                win = x[lo:t + 1][gm[lo:t + 1] == val]
                win = win[np.isfinite(win)]
                if len(win) == 0:
                    continue
                mu, sd = float(win.mean()), float(win.std())
                if sd > 0:
                    win = np.clip(win, mu - kstd * sd, mu + kstd * sd)
                out[t, miss & (gm[t] == val)] = float(win.mean())
        return out
    _arity(name, ev, 2)
    x = _cs(_need_matrix(ev[0], name, env), env)
    g = ev[1]
    garr = g.arr if isinstance(g, GroupVal) else _need_matrix(g, name, env)
    if name == 'group_mean':
        gm = _group_neutralize(np.where(np.isfinite(x), x, 0.0), g) if isinstance(g, GroupVal) else x
        # mean = x - neutralized(x) where valid
        cnt = np.isfinite(x).astype(np.float64)
        if isinstance(g, GroupVal):
            out = x - _group_neutralize(x, g)
            return np.where(np.isfinite(x), out, np.nan)
        return _group_apply(x, garr, lambda row, mask: np.full_like(row[mask], row[mask].mean()), None)
    if name == 'group_rank':
        def _grank(row, mask):
            v = row[mask]
            ranks = _avg_rank0(v)  # ties share average rank (audit P1-8)
            res = np.full_like(row, np.nan)
            res[mask] = ranks / max(len(v) - 1, 1)
            return res
        return _group_apply(x, garr, _grank, None)
    if name == 'group_zscore':
        def _gz(row, mask):
            v = row[mask]
            sd = v.std()
            res = np.full_like(row, np.nan)
            res[mask] = (v - v.mean()) / sd if sd > 1e-12 else 0.0
            return res
        return _group_apply(x, garr, _gz, None)
    # group_scale: scale within group to sum|.|=1
    def _gsc(row, mask):
        v = row[mask]
        s = np.abs(v).sum()
        res = np.full_like(row, np.nan)
        res[mask] = v / s if s > 1e-12 else 0.0
        return res
    return _group_apply(x, garr, _gsc, None)


@_register('regression_neut')
def _op_regression_neut(name, node, env, args, ev):
    # regression_neut(x, f1, f2, ...): cross-sectional residual of x
    # after regressing on factors (plus intercept) each day.
    # x = beta*f + eps -> returns eps.
    _arity(name, ev, 2, 6)
    x = _cs(_need_matrix(ev[0], name, env), env)
    factors = [_need_matrix(v, name, env) for v in ev[1:]]
    T, N = x.shape
    out = np.full_like(x, np.nan)
    for t in range(T):
        y = x[t]
        cols = [f[t] for f in factors]
        valid = np.isfinite(y)
        for c in cols:
            valid &= np.isfinite(c)
        k = int(valid.sum())
        nfac = len(cols)
        if k < nfac + 2:
            continue
        Y = y[valid]
        F = np.column_stack([np.ones(k)] + [c[valid] for c in cols])
        try:
            beta, *_ = np.linalg.lstsq(F, Y, rcond=None)
            resid = Y - F @ beta
        except np.linalg.LinAlgError:
            continue
        row = np.full(N, np.nan)
        row[valid] = resid
        out[t] = row
    return out
