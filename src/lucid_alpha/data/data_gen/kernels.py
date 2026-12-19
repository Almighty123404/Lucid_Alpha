"""Small rolling/cross-sectional NumPy helpers used by the generator."""
import numpy as np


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


def _cs_z(x):
    m = np.isfinite(x)
    cnt = m.sum(1, keepdims=True)
    s = np.where(m, x, 0.0).sum(1, keepdims=True)
    mean = np.where(cnt > 0, s / np.maximum(cnt, 1), 0.0)
    v = np.where(m, (x - mean) ** 2, 0.0).sum(1, keepdims=True)
    sd = np.sqrt(v / np.maximum(cnt - 1, 1))
    sd = np.where(sd > 0, sd, 1.0)
    z = (x - mean) / sd
    return np.where(m, z, np.nan)


def _rank1d(v):
    order = np.argsort(v, kind='stable')
    ranks = np.empty(len(v))
    ranks[order] = np.arange(len(v))
    return ranks / (len(v) - 1)


def _blackout_masks(rng, T, N, day_prob, min_cov, max_dur):
    blackout = np.zeros(T, dtype=bool)
    t = 0
    while t < T:
        if rng.random() < day_prob:
            dur = int(rng.integers(1, max_dur + 1))
            blackout[t:t + dur] = True
            t += dur
        else:
            t += 1
    return blackout
