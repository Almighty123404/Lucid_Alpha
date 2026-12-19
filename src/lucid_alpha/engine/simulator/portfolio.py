"""Portfolio construction: neutralization, decay, signal-to-weights and delay."""
import numpy as np

from .universe import MIN_NAMES, _shift_rows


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
