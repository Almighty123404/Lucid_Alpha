"""The Panel container, its fingerprint and provenance validation, and data caveats."""
import numpy as np
from dataclasses import dataclass, field


@dataclass
class Panel:
    dates: np.ndarray
    fields: dict
    vector_fields: dict
    groups: dict
    subuniverse: np.ndarray
    # Core Operational Invariant 2 — STRICT LINEAGE. dataset_id is the content
    # fingerprint of the panel (sha256 over shapes + array bytes + build
    # params). Empty string = unlogged provenance: any alpha evaluated on such
    # a panel is assigned DSR = 0 and blocked from promotion (see selection.py).
    dataset_id: str = ""
    # Optional PIT provenance. Empty maps preserve legacy hand-built panels;
    # generated panels populate publication grids for served fundamentals.
    knowledge_ts: dict = field(default_factory=dict)
    period_end: dict = field(default_factory=dict)
    report_lag_days: dict = field(default_factory=dict)
    # Human-readable caveats carried into every simulate() report (audit
    # P0-4/P0-5): what this panel can and cannot be evidence of.
    data_caveats: list = field(default_factory=list)


def validate_panel_provenance(panel, require=False):
    """Validate attached PIT publication metadata without changing lineage."""
    if not panel.knowledge_ts:
        if require:
            raise ValueError("panel has no PIT provenance metadata")
        return True
    T, N = panel.fields['returns'].shape
    decisions = panel.dates.astype('datetime64[D]')
    for name, knowledge in panel.knowledge_ts.items():
        if name not in panel.fields or np.asarray(knowledge).shape != (T, N):
            raise ValueError(f"PIT knowledge shape missing/invalid for {name}")
        k = np.asarray(knowledge).astype('datetime64[D]')
        finite = np.isfinite(panel.fields[name])
        bad = finite & ~(k <= decisions[:, None])
        if bad.any():
            t, s = np.argwhere(bad)[0]
            raise ValueError(f"PIT knowledge violation {name} day {t} sid {s}")
        lag = int(panel.report_lag_days.get(name, 0))
        if lag < 0:
            raise ValueError(f"negative PIT report lag for {name}")
        period = panel.period_end.get(name)
        if period is not None:
            p = np.asarray(period).astype('datetime64[D]')
            if p.shape != (T, N):
                raise ValueError(f"PIT period_end shape invalid for {name}")
            bad_period = finite & ~(p <= decisions[:, None] - np.timedelta64(lag, 'D'))
            if bad_period.any():
                t, s = np.argwhere(bad_period)[0]
                raise ValueError(f"PIT period violation {name} day {t} sid {s}")
    return True


def fingerprint_panel(dates, fields, vector_fields, groups=None, subuniverse=None, **params):
    """Deterministic content fingerprint (hex sha256) for lineage logging."""
    import hashlib
    import json as _json
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(dates.astype('datetime64[D]').astype(np.int64)).tobytes())
    for k in sorted(fields):
        v = np.ascontiguousarray(fields[k])
        h.update(k.encode() + str(v.shape).encode() + str(v.dtype).encode())
        finite = np.isfinite(v)
        h.update(finite.tobytes())
        h.update(np.where(finite, v, 0.0).tobytes())
    for k in sorted(vector_fields):
        for p in vector_fields[k]:
            v = np.ascontiguousarray(p)
            h.update(k.encode() + str(v.shape).encode() + str(v.dtype).encode())
            finite = np.isfinite(v)
            h.update(finite.tobytes())
            h.update(np.where(finite, v, 0.0).tobytes())
    if groups is not None:
        for k in sorted(groups):
            v = np.ascontiguousarray(groups[k])
            h.update(b"group:" + k.encode() + str(v.shape).encode() + str(v.dtype).encode())
            h.update(v.tobytes())
    if subuniverse is not None:
        v = np.ascontiguousarray(np.asarray(subuniverse, dtype=np.bool_))
        h.update(b"subuniverse:" + str(v.shape).encode() + v.tobytes())
    h.update(_json.dumps(params, sort_keys=True, default=str).encode())
    return h.hexdigest()


SYNTHETIC_CAVEAT = ("SYNTHETIC panel: EDGE coefficients and dated regimes were tuned with "
                    "knowledge of specific alphas, so a pass here is a plumbing check, not "
                    "evidence of a real edge (audit P0-4). Measure false positives with "
                    "generate(edge_scale=0.0).")


NULL_CAVEAT = ("NULL synthetic panel (edge_scale=0): no planted edge exists; every gate "
               "pass is a false positive.")
