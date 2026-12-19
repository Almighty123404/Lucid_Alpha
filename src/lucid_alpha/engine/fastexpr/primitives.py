"""NumPy numerical kernels behind the operators: cross-sectional ranks/quantiles, rolling windows, group transforms."""
import numpy as np


def _shift(x, k):
    out = np.full_like(x, np.nan)
    if k < x.shape[0]:
        out[k:] = x[:x.shape[0] - k]
    return out


def _avg_rank0(v):
    """0-based ranks with ties sharing their AVERAGE rank (audit P1-8).

    A stable argsort gave tied values distinct ranks ordered by column index,
    which leaks whatever the column order encodes (on the real panel: market
    cap order) into any discrete signal.
    """
    k = len(v)
    order = np.argsort(v, kind='stable')
    sv = v[order]
    ranks = np.empty(k)
    i = 0
    while i < k:
        j = i
        while j + 1 < k and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j)
        i = j + 1
    return ranks


def _cs_rank(x):
    out = np.full(x.shape, np.nan)
    for t in range(x.shape[0]):
        row = x[t]
        m = np.isfinite(row)
        k = int(m.sum())
        if k < 2:
            continue
        out[t, m] = _avg_rank0(row[m]) / (k - 1)
    return out


def _cs_quantile_p(x):
    """Plotting-position probabilities (r + 0.5)/k in (0, 1) per row, with
    average ranks for ties. Audit P1-7: clipping rank in [0,1] at 1e-9 sent
    the extreme names to +/-6 sigma under the Gaussian driver."""
    out = np.full(x.shape, np.nan)
    for t in range(x.shape[0]):
        row = x[t]
        m = np.isfinite(row)
        k = int(m.sum())
        if k < 2:
            continue
        out[t, m] = (_avg_rank0(row[m]) + 0.5) / k
    return out


_PPF_A = np.array([-39.69683028665376, 220.9460984245205, -275.9285104469687, 138.3577518672690, -30.66479806614716, 2.506628277459239])


_PPF_B = np.array([-54.47609879822406, 161.5858368580409, -155.6989798598866, 66.80131188771972, -13.28068155288572])


_PPF_C = np.array([-0.007784894002430293, -0.3223964580411365, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783])


_PPF_D = np.array([0.007784695709041462, 0.3224671290700398, 2.445134137142996, 3.754408661907416])


def _norm_ppf(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    # NaN in -> NaN out. np.empty_like left NaN cells as UNINITIALIZED memory
    # (none of the three branches matches NaN), so quantile()/ts_quantile()
    # returned garbage like 2e4 on missing data (found during audit fixes).
    out = np.full_like(p, np.nan, dtype=np.float64)
    pl = 0.02425
    central = (p >= pl) & (p <= 1 - pl)
    q = p[central] - 0.5
    r = q * q
    num = ((((_PPF_A[0] * r + _PPF_A[1]) * r + _PPF_A[2]) * r + _PPF_A[3]) * r + _PPF_A[4]) * r + _PPF_A[5]
    den = ((((_PPF_B[0] * r + _PPF_B[1]) * r + _PPF_B[2]) * r + _PPF_B[3]) * r + _PPF_B[4]) * r + 1
    out[central] = q * num / den
    lower = p < pl
    q = np.sqrt(-2 * np.log(p[lower]))
    num = ((((_PPF_C[0] * q + _PPF_C[1]) * q + _PPF_C[2]) * q + _PPF_C[3]) * q + _PPF_C[4]) * q + _PPF_C[5]
    den = ((((_PPF_D[0] * q + _PPF_D[1]) * q + _PPF_D[2]) * q + _PPF_D[3]) * q + 1)
    out[lower] = num / den
    upper = p > 1 - pl
    q = np.sqrt(-2 * np.log(1 - p[upper]))
    num = ((((_PPF_C[0] * q + _PPF_C[1]) * q + _PPF_C[2]) * q + _PPF_C[3]) * q + _PPF_C[4]) * q + _PPF_C[5]
    den = ((((_PPF_D[0] * q + _PPF_D[1]) * q + _PPF_D[2]) * q + _PPF_D[3]) * q + 1)
    out[upper] = -num / den
    return out


def _group_neutralize(x, g):
    out = x.copy()
    for val in np.unique(g.arr):
        cols = g.arr == val
        sub = out[:, cols]
        valid = np.isfinite(sub)
        cnt = valid.sum(1)
        ssum = np.where(valid, sub, 0.0).sum(1)
        mean = np.where(cnt > 0, ssum / np.maximum(cnt, 1), 0.0)
        out[:, cols] = sub - mean[:, None]
    return out


def _roll_mean(x, w):
    T, N = x.shape
    xm = np.where(np.isfinite(x), x, 0.0)
    vm = np.isfinite(x).astype(np.float64)
    cx = np.vstack([np.zeros((1, N)), np.cumsum(xm, 0)])
    cv = np.vstack([np.zeros((1, N)), np.cumsum(vm, 0)])
    S = cx[w:] - cx[:-w]
    C = cv[w:] - cv[:-w]
    out = np.full_like(x, np.nan)
    out[w - 1:] = np.where(C > 0, S / np.maximum(C, 1e-12), np.nan)
    return out


def _roll_std(x, w):
    T, N = x.shape
    # Variance is shift-invariant: centre each column on its own mean first
    # so the cumulative-sum form does not cancel catastrophically on
    # large-level fields (audit P2). Exact in real arithmetic, no look-ahead.
    with np.errstate(invalid='ignore'):
        c0 = np.nanmean(np.where(np.isfinite(x), x, np.nan), axis=0)
    x = x - np.where(np.isfinite(c0), c0, 0.0)[None, :]
    xm = np.where(np.isfinite(x), x, 0.0)
    x2 = xm * xm
    vm = np.isfinite(x).astype(np.float64)
    cx = np.vstack([np.zeros((1, N)), np.cumsum(xm, 0)])
    cx2 = np.vstack([np.zeros((1, N)), np.cumsum(x2, 0)])
    cv = np.vstack([np.zeros((1, N)), np.cumsum(vm, 0)])
    S = cx[w:] - cx[:-w]
    S2 = cx2[w:] - cx2[:-w]
    C = cv[w:] - cv[:-w]
    out = np.full_like(x, np.nan)
    mean = np.where(C > 0, S / np.maximum(C, 1e-12), 0.0)
    var = np.maximum(S2 / np.maximum(C, 1e-12) - mean * mean, 0.0)
    out[w - 1:] = np.where(C > 0, np.sqrt(var), np.nan)
    return out


def _roll_sum(x, w):
    T, N = x.shape
    xm = np.where(np.isfinite(x), x, 0.0)
    vm = np.isfinite(x).astype(np.float64)
    cx = np.vstack([np.zeros((1, N)), np.cumsum(xm, 0)])
    cv = np.vstack([np.zeros((1, N)), np.cumsum(vm, 0)])
    S = cx[w:] - cx[:-w]
    C = cv[w:] - cv[:-w]
    out = np.full_like(x, np.nan)
    out[w - 1:] = np.where(C > 0, S, np.nan)
    return out


def _roll_product(x, w):
    # NaN-ignored product; NaN if no valid obs in window. First w-1 rows NaN.
    T, N = x.shape
    out = np.full_like(x, np.nan)
    for t in range(w - 1, T):
        win = x[t - w + 1:t + 1]
        valid = np.isfinite(win)
        prod = np.where(valid, win, 1.0).prod(0)
        cnt = valid.sum(0)
        out[t] = np.where(cnt > 0, prod, np.nan)
    return out


def _roll_count_nans(x, w):
    T, N = x.shape
    vm = (~np.isfinite(x)).astype(np.float64)
    cv = np.vstack([np.zeros((1, N)), np.cumsum(vm, 0)])
    C = cv[w:] - cv[:-w]
    out = np.full_like(x, np.nan)
    out[w - 1:] = C
    return out


def _roll_min_max(x, w):
    # Rolling min/max ignoring NaN. NaN if no valid obs. First w-1 rows NaN.
    T, N = x.shape
    mn = np.full_like(x, np.nan)
    mx = np.full_like(x, np.nan)
    for t in range(w - 1, T):
        win = x[t - w + 1:t + 1]
        with np.errstate(invalid='ignore'):
            has = np.isfinite(win).any(0)
            mn[t] = np.where(has, np.nanmin(np.where(np.isfinite(win), win, np.inf), axis=0), np.nan)
            mx[t] = np.where(has, np.nanmax(np.where(np.isfinite(win), win, -np.inf), axis=0), np.nan)
    return mn, mx


def _roll_arg_extreme(x, w, which='max'):
    T, N = x.shape
    out = np.full_like(x, np.nan)
    for t in range(w - 1, T):
        win = x[t - w + 1:t + 1]
        valid = np.isfinite(win)
        cnt = valid.sum(0)
        masked = np.where(valid, win, -np.inf if which == 'max' else np.inf)
        idx = np.argmax(masked, axis=0) if which == 'max' else np.argmin(masked, axis=0)
        days = (w - 1) - idx
        out[t] = np.where(cnt > 0, days.astype(np.float64), np.nan)
    return out


def _cs_mean_std(x):
    m = np.isfinite(x)
    cnt = m.sum(1, keepdims=True)
    s = np.where(m, x, 0.0).sum(1, keepdims=True)
    mean = np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)
    v = np.where(m, (x - mean) ** 2, 0.0).sum(1, keepdims=True)
    sd = np.sqrt(v / np.maximum(cnt - 1, 1))
    return mean, sd, cnt
