"""Time-series operators (ts_* and friends)."""
import numpy as np

from .evaluator import _arith, _arity, _need_matrix, _need_window, _register, eval_node
from .nodes import Call
from .primitives import _norm_ppf, _roll_arg_extreme, _roll_count_nans, _roll_mean, _roll_min_max, _roll_product, _roll_std, _roll_sum, _shift


@_register('ts_mean')
def _op_ts_mean(name, node, env, args, ev):
    _arity(name, ev, 2)
    w = _need_window(node, name)
    return _roll_mean(_need_matrix(ev[0], name, env), w)


@_register('ts_std_dev')
def _op_ts_std_dev(name, node, env, args, ev):
    _arity(name, ev, 2)
    w = _need_window(node, name)
    return _roll_std(_need_matrix(ev[0], name, env), w)


@_register('ts_zscore')
def _op_ts_zscore(name, node, env, args, ev):
    _arity(name, ev, 2)
    w = _need_window(node, name)
    x = _need_matrix(ev[0], name, env)
    mean = _roll_mean(x, w)
    sd = _roll_std(x, w)
    with np.errstate(divide='ignore', invalid='ignore'):
        out = (x - mean) / sd
    return np.where(np.isinf(out), np.nan, out)


@_register('ts_decay_linear')
def _op_ts_decay_linear(name, node, env, args, ev):
    _arity(name, ev, 2)
    w = _need_window(node, name)
    x = _need_matrix(ev[0], name, env)
    xm = np.where(np.isfinite(x), x, 0.0)
    vm = np.isfinite(x).astype(np.float64)
    num = np.zeros_like(xm)
    den = np.zeros_like(vm)
    for i in range(w):
        wt = w - i
        num += wt * _shift(xm, i)
        den += wt * _shift(vm, i)
    out = np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)
    out[:w - 1] = np.nan
    return out


@_register('ts_delta')
def _op_ts_delta(name, node, env, args, ev):
    _arity(name, ev, 2)
    w = _need_window(node, name)
    x = _need_matrix(ev[0], name, env)
    return _arith('-', x, _shift(x, w), name)


@_register('ts_backfill')
def _op_ts_backfill(name, node, env, args, ev):
    _arity(name, ev, 2)
    w = _need_window(node, name)
    x = _need_matrix(ev[0], name, env)
    out = x.copy()
    for i in range(1, w + 1):
        miss = ~np.isfinite(out)
        if not miss.any():
            break
        sh = _shift(x, i)
        take = miss & np.isfinite(sh)
        out[take] = sh[take]
    return out


@_register('ts_rank')
def _op_ts_rank(name, node, env, args, ev):
    _arity(name, ev, 2)
    w = _need_window(node, name)
    x = _need_matrix(ev[0], name, env)
    valid = np.isfinite(x)
    less = np.zeros_like(x)
    eq = np.zeros_like(x)
    cnt = np.zeros_like(x)
    for i in range(w):
        sh = _shift(x, i)
        shv = np.isfinite(sh)
        both = valid & shv
        less += (both & (sh < x)).astype(np.float64)
        if i > 0:
            eq += (both & (sh == x)).astype(np.float64)
        cnt += both.astype(np.float64)
    # Audit P2: rank of today within its window on [0, 1] (was
    # less/cnt, max (w-1)/w); ties count half. One valid obs -> 0.5.
    ok = (np.arange(x.shape[0]) >= w - 1)[:, None] & (cnt > 0)
    r = np.where(cnt > 1, (less + 0.5 * eq) / np.maximum(cnt - 1, 1e-12), 0.5)
    return np.where(ok, r, np.nan)


@_register('ts_covariance')
def _op_ts_covariance(name, node, env, args, ev):
    _arity(name, ev, 3)
    w = _need_window(node, name, 2)
    x = _need_matrix(ev[0], name, env)
    y = _need_matrix(ev[1], name, env)
    valid = (np.isfinite(x) & np.isfinite(y)).astype(np.float64)
    with np.errstate(invalid='ignore'):  # shift-invariant centring (audit P2)
        cx0 = np.nanmean(np.where(valid > 0, x, np.nan), axis=0)
        cy0 = np.nanmean(np.where(valid > 0, y, np.nan), axis=0)
    xv = np.where(valid > 0, x - np.where(np.isfinite(cx0), cx0, 0.0)[None, :], 0.0)
    yv = np.where(valid > 0, y - np.where(np.isfinite(cy0), cy0, 0.0)[None, :], 0.0)
    xy = xv * yv
    T, N = x.shape
    cs = lambda a: np.vstack([np.zeros((1, N)), np.cumsum(a, 0)])
    Sx = cs(xv)[w:] - cs(xv)[:-w]
    Sy = cs(yv)[w:] - cs(yv)[:-w]
    Sxy = cs(xy)[w:] - cs(xy)[:-w]
    C = cs(valid)[w:] - cs(valid)[:-w]
    out = np.full_like(x, np.nan)
    Csafe = np.maximum(C, 1e-12)
    cov = Sxy / Csafe - (Sx / Csafe) * (Sy / Csafe)
    out[w - 1:] = np.where(C > 0, cov, np.nan)
    return out


# ---- Batch 2: time-series rollers ----
@_register('ts_delay')
def _op_ts_delay(name, node, env, args, ev):
    _arity(name, ev, 2)
    w = _need_window(node, name)
    return _shift(_need_matrix(ev[0], name, env), w)


@_register('ts_sum')
def _op_ts_sum(name, node, env, args, ev):
    _arity(name, ev, 2)
    w = _need_window(node, name)
    return _roll_sum(_need_matrix(ev[0], name, env), w)


@_register('ts_product')
def _op_ts_product(name, node, env, args, ev):
    _arity(name, ev, 2)
    w = _need_window(node, name)
    return _roll_product(_need_matrix(ev[0], name, env), w)


@_register('ts_count_nans')
def _op_ts_count_nans(name, node, env, args, ev):
    _arity(name, ev, 2)
    w = _need_window(node, name)
    return _roll_count_nans(_need_matrix(ev[0], name, env), w)


@_register('ts_av_diff')
def _op_ts_av_diff(name, node, env, args, ev):
    _arity(name, ev, 2)
    w = _need_window(node, name)
    x = _need_matrix(ev[0], name, env)
    return _arith('-', x, _roll_mean(x, w), name)


@_register('ts_scale')
def _op_ts_scale(name, node, env, args, ev):
    _arity(name, ev, 2, 3)
    w = _need_window(node, name)
    const = float(ev[2]) if len(ev) >= 3 else 0.0
    x = _need_matrix(ev[0], name, env)
    mn, mx = _roll_min_max(x, w)
    with np.errstate(divide='ignore', invalid='ignore'):
        out = (x - mn) / (mx - mn) + const
    return np.where(np.isinf(out), np.nan, out)


@_register('ts_step')
def _op_ts_step(name, node, env, args, ev):
    _arity(name, ev, 1)
    # ts_step(1): day counter broadcast to panel shape
    T, N = env.panel.fields['returns'].shape
    base = np.arange(T, dtype=np.float64)[:, None]
    return np.repeat(base, N, axis=1)


@_register('ts_arg_max', 'ts_arg_min')
def _op_ts_arg_max(name, node, env, args, ev):
    _arity(name, ev, 2)
    w = _need_window(node, name)
    x = _need_matrix(ev[0], name, env)
    return _roll_arg_extreme(x, w, 'max' if name == 'ts_arg_max' else 'min')


@_register('kth_element')
def _op_kth_element(name, node, env, args, ev):
    # kth_element(x, d, k): k-th most recent valid value (k=1 -> current-or-latest)
    _arity(name, ev, 3)
    w = _need_window(node, name, 1)
    x = _need_matrix(ev[0], name, env)
    k = int(float(ev[2])) if isinstance(ev[2], (int, float)) else 1
    k = max(1, k)
    T, N = x.shape
    out = np.full_like(x, np.nan)
    for t in range(T):
        lo = max(0, t - w + 1)
        win = x[lo:t + 1][::-1]  # most recent first
        cnt = np.zeros(N, dtype=int)
        acc = np.full(N, np.nan)
        for r in range(win.shape[0]):
            take = np.isfinite(win[r]) & np.isnan(acc)
            if (cnt[take] + 1 == k).any():
                hit = take & ((cnt + 1) == k)
                acc[hit] = win[r, hit]
            cnt[take] += 1
            if np.isfinite(acc).all():
                break
        out[t] = acc
    out[:w - 1] = np.nan
    return out


@_register('last_diff_value')
def _op_last_diff_value(name, node, env, args, ev):
    _arity(name, ev, 2)
    w = _need_window(node, name)
    x = _need_matrix(ev[0], name, env)
    T, N = x.shape
    out = np.full_like(x, np.nan)
    for t in range(T):
        cur = x[t]
        lo = max(0, t - w)
        for k in range(1, t - lo + 1):
            prev = x[t - k]
            diff = np.isfinite(cur) & np.isfinite(prev) & (prev != cur)
            hit = diff & np.isnan(out[t])
            out[t, hit] = prev[hit]
            if np.isfinite(out[t]).all() or (out[t][np.isfinite(cur)] != out[t][np.isfinite(cur)]).all():
                pass
        # only keep where found
    return out


@_register('days_from_last_change')
def _op_days_from_last_change(name, node, env, args, ev):
    _arity(name, ev, 1)
    x = _need_matrix(ev[0], name, env)
    T, N = x.shape
    out = np.full_like(x, np.nan)
    last_ch = np.full(N, np.nan)
    prev = np.full(N, np.nan)
    for t in range(T):
        cur = x[t]
        both = np.isfinite(cur) & np.isfinite(prev)
        changed = both & (cur != prev)
        first = np.isfinite(cur) & ~np.isfinite(prev)
        last_ch[changed | first] = t
        out[t] = t - last_ch
        prev = cur
    return out


@_register('ts_corr')
def _op_ts_corr(name, node, env, args, ev):
    _arity(name, ev, 3)
    w = _need_window(node, name, 2)
    x = _need_matrix(ev[0], name, env)
    y = _need_matrix(ev[1], name, env)
    T, N = x.shape
    out = np.full_like(x, np.nan)
    for t in range(w - 1, T):
        xw, yw = x[t - w + 1:t + 1], y[t - w + 1:t + 1]
        valid = np.isfinite(xw) & np.isfinite(yw)
        cnt = valid.sum(0)
        xm = np.where(valid, xw, 0.0).sum(0) / np.maximum(cnt, 1)
        ym = np.where(valid, yw, 0.0).sum(0) / np.maximum(cnt, 1)
        dx = np.where(valid, xw - xm, 0.0)
        dy = np.where(valid, yw - ym, 0.0)
        sxx = (dx * dx).sum(0)
        syy = (dy * dy).sum(0)
        sxy = (dx * dy).sum(0)
        den = np.sqrt(sxx * syy)
        out[t] = np.where((cnt >= 2) & (den > 1e-12), sxy / np.maximum(den, 1e-12), np.nan)
    return out


@_register('ts_regression')
def _op_ts_regression(name, node, env, args, ev):
    # ts_regression(y, x, d, lag=0, rettype=0): 0=slope 1=intercept 2=residual
    _arity(name, ev, 3, 5)
    w = _need_window(node, name, 2)
    y = _need_matrix(ev[0], name, env)
    x = _need_matrix(ev[1], name, env)
    lag = int(float(ev[3])) if len(ev) >= 4 else 0
    rettype = int(float(ev[4])) if len(ev) >= 5 else 0
    xs = _shift(x, lag) if lag else x
    T, N = y.shape
    out = np.full_like(y, np.nan)
    for t in range(w - 1, T):
        yw, xw = y[t - w + 1:t + 1], xs[t - w + 1:t + 1]
        valid = np.isfinite(yw) & np.isfinite(xw)
        cnt = valid.sum(0)
        xm = np.where(valid, xw, 0.0).sum(0) / np.maximum(cnt, 1)
        ym = np.where(valid, yw, 0.0).sum(0) / np.maximum(cnt, 1)
        dx = np.where(valid, xw - xm, 0.0)
        dy = np.where(valid, yw - ym, 0.0)
        sxx = (dx * dx).sum(0)
        sxy = (dx * dy).sum(0)
        slope = np.where(sxx > 1e-12, sxy / np.maximum(sxx, 1e-12), np.nan)
        intercept = ym - slope * xm
        if rettype == 1:
            out[t] = np.where(cnt >= 2, intercept, np.nan)
        elif rettype == 2:
            out[t] = np.where(cnt >= 2, y[t] - (slope * xs[t] + intercept), np.nan)
        else:
            out[t] = np.where(cnt >= 2, slope, np.nan)
    return out


@_register('ts_quantile')
def _op_ts_quantile(name, node, env, args, ev):
    # ts_quantile(x, d): gaussianized time-rank (driver string unsupported -> gaussian)
    _arity(name, ev, 2, 3)
    w = _need_window(node, name)
    x = _need_matrix(ev[0], name, env)
    tr = eval_node(Call('ts_rank', [node.args[0], node.args[1]]), env)
    return _norm_ppf(np.clip(tr, 1e-9, 1 - 1e-9))
