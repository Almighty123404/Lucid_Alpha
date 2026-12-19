"""Cross-sectional operators: rank, quantile, zscore, normalize, winsorize, scale, bucket."""
import numpy as np

from .evaluator import GroupVal, _arity, _cs, _need_matrix, _register
from .primitives import _cs_mean_std, _cs_quantile_p, _cs_rank, _norm_ppf


@_register('rank')
def _op_rank(name, node, env, args, ev):
    _arity(name, ev, 1)
    return _cs_rank(_cs(_need_matrix(ev[0], name, env), env))


@_register('quantile')
def _op_quantile(name, node, env, args, ev):
    # quantile(x, driver=1): 0=uniform (plain rank), 1=gaussian (default),
    # 2=cauchy (tan(pi*(p-0.5))). Always dimensionless Unit[] (Sec 4.4).
    _arity(name, ev, 1, 2)
    r = _cs_quantile_p(_cs(_need_matrix(ev[0], name, env), env))
    driver = int(float(ev[1])) if len(ev) >= 2 else 1
    if driver == 0:
        return r
    if driver == 2:
        with np.errstate(over='ignore', invalid='ignore'):
            out = np.tan(np.pi * (r - 0.5))
        return np.where(np.isinf(out), np.nan, out)
    return _norm_ppf(r)


# ---- Batch 1: cross-sectional ----
@_register('zscore')
def _op_zscore(name, node, env, args, ev):
    _arity(name, ev, 1)
    x = _cs(_need_matrix(ev[0], name, env), env)
    mean, sd, cnt = _cs_mean_std(x)
    with np.errstate(divide='ignore', invalid='ignore'):
        out = (x - mean) / np.where(sd > 1e-12, sd, np.nan)
    return np.where(np.isinf(out), np.nan, out)


@_register('normalize')
def _op_normalize(name, node, env, args, ev):
    # normalize(x, useStd=false, limit=0.0): demean; /std if useStd; clamp to [-limit,limit]
    _arity(name, ev, 1, 3)
    x = _cs(_need_matrix(ev[0], name, env), env)
    use_std = bool(ev[1]) if len(ev) >= 2 else False
    limit = float(ev[2]) if len(ev) >= 3 else 0.0
    mean, sd, cnt = _cs_mean_std(x)
    out = x - mean
    if use_std:
        out = out / np.where(sd > 1e-12, sd, np.nan)
    if limit and limit > 0:
        out = np.clip(out, -limit, limit)
    return np.where(np.isinf(out), np.nan, out)


@_register('winsorize')
def _op_winsorize(name, node, env, args, ev):
    # winsorize(x, std=4): clamp to mean +/- std*sd
    _arity(name, ev, 1, 2)
    x = _cs(_need_matrix(ev[0], name, env), env)
    k = float(ev[1]) if len(ev) >= 2 else 4.0
    mean, sd, cnt = _cs_mean_std(x)
    lo = mean - k * sd
    hi = mean + k * sd
    return np.where(np.isfinite(x), np.clip(x, lo, hi), np.nan)


@_register('scale')
def _op_scale(name, node, env, args, ev):
    # scale(x, scale=1, longscale=1, shortscale=1)
    _arity(name, ev, 1, 4)
    x = _cs(_need_matrix(ev[0], name, env), env)
    sc = float(ev[1]) if len(ev) >= 2 else 1.0
    ls = float(ev[2]) if len(ev) >= 3 else 1.0
    ss = float(ev[3]) if len(ev) >= 4 else 1.0
    out = np.full_like(x, np.nan)
    for t in range(x.shape[0]):
        row = x[t]
        m = np.isfinite(row)
        if m.sum() == 0:
            continue
        pos = row[m] > 0
        neg = row[m] < 0
        pv = row[m][pos]
        nv = np.abs(row[m][neg])
        ps, ns = pv.sum(), nv.sum()
        r = np.zeros_like(row[m])
        if ps > 1e-12:
            r[pos] = pv / ps * sc * ls
        if ns > 1e-12:
            r[neg] = -nv / ns * sc * ss
        out[t, m] = r
    return out


@_register('bucket', 'densify')
def _op_bucket(name, node, env, args, ev):
    if name == 'bucket':
        # bucket(x, nbuckets=10) or bucket(x, low, high, step): returns Group ids per row.
        # Parser has no strings, so numeric form only. Returns Matrix of ids (float)
        # so it composes with group_* which accept Matrix groups.
        _arity(name, ev, 2, 4)
        x = _need_matrix(ev[0], name, env)
        if len(ev) == 2:
            n = max(2, int(float(ev[1])))
            r = _cs_rank(_cs(x, env))
            out = np.floor(np.clip(r, 0, 1 - 1e-9) * n)
            return np.where(np.isfinite(x), out, np.nan)
        lo, hi = float(ev[1]), float(ev[2])
        step = float(ev[3]) if len(ev) >= 4 else (hi - lo) / 10.0
        out = np.floor((x - lo) / step)
        return np.where(np.isfinite(x), out, np.nan)
    _arity(name, ev, 1)
    x = ev[0]
    if isinstance(x, GroupVal):
        uniq = sorted(set(x.arr.tolist()))
        remap = {v: i for i, v in enumerate(uniq)}
        return GroupVal(np.array([remap[v] for v in x.arr]))
    m = _need_matrix(x, name, env)
    out = np.full_like(m, np.nan)
    for t in range(m.shape[0]):
        row = m[t]
        vals = sorted(set(row[np.isfinite(row)].tolist()))
        remap = {v: i for i, v in enumerate(vals)}
        out[t] = np.array([remap.get(v, np.nan) for v in row])
    return np.where(np.isfinite(m), out, np.nan)
