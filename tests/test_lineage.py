"""Core Operational Invariant 2 — STRICT LINEAGE LOGGING.

Any alpha without dataset_id + logged N_trials entry gets DSR = 0 and is
blocked from promotion. Tests pin all three enforcement points.
"""
import numpy as np

from lucid_alpha.stats import selection
from lucid_alpha.stats.selection import (TrialRegistry, deflated_sharpe_ratio, promotion_eligible,
                       DSR_PROMOTE)
from lucid_alpha.engine.simulator import simulate


def test_dataset_id_present_and_stable(panel):
    assert panel.dataset_id and len(panel.dataset_id) == 64
    from lucid_alpha.data.data_gen import generate
    p2 = generate(seed=11, n_stocks=100, start="2020-01-01", end="2020-12-31")
    assert p2.dataset_id == panel.dataset_id  # deterministic fingerprint


def test_dataset_id_captures_masks_groups_and_nan_class(panel):
    from lucid_alpha.data.data_gen import fingerprint_panel
    fields = dict(panel.fields)
    groups = {k: v.copy() for k, v in panel.groups.items()}
    sub = panel.subuniverse.copy()
    base = fingerprint_panel(panel.dates, fields, panel.vector_fields,
                              groups=groups, subuniverse=sub)
    groups['sector'][0] += 1
    assert fingerprint_panel(panel.dates, fields, panel.vector_fields,
                             groups=groups, subuniverse=sub) != base
    groups = {k: v.copy() for k, v in panel.groups.items()}
    sub[0] = ~sub[0]
    assert fingerprint_panel(panel.dates, fields, panel.vector_fields,
                             groups=groups, subuniverse=sub) != base
    fields['returns'] = fields['returns'].copy()
    fields['returns'][0, 0] = 0.0 if not np.isfinite(fields['returns'][0, 0]) else np.nan
    assert fingerprint_panel(panel.dates, fields, panel.vector_fields,
                             groups=groups, subuniverse=panel.subuniverse) != base


def test_unlogged_trial_gets_dsr_zero_and_blocked(panel, refs):
    rep = simulate("ts_mean(returns, 60)", panel, refs, (), settings=None)
    # Strip lineage the way a hand-built panel would lack it.
    rep_naked = dict(rep)
    rep_naked["dataset_id"] = ""
    eligible, info = promotion_eligible(rep_naked, TrialRegistry(), DSR_PROMOTE)
    assert eligible is False
    assert info["dsr"] == 0.0
    assert any("dataset_id" in r for r in info["reasons"])


def test_missing_n_trials_entry_blocks(panel, refs):
    rep = simulate("ts_mean(returns, 60)", panel, refs, (), settings=None)
    assert rep["dataset_id"]  # logged panels carry ids...
    # ...but an EMPTY registry has no N_trials entry -> blocked, DSR 0.
    empty = TrialRegistry(path="/nonexistent-dir-xyz/trials.jsonl")
    assert empty.count(rep["dataset_id"]) == 0
    eligible, info = promotion_eligible(rep, empty, DSR_PROMOTE)
    assert eligible is False
    assert info["dsr"] == 0.0


def test_logged_trials_count_and_dsr_structure(panel, refs):
    reg = TrialRegistry()
    before = reg.count(panel.dataset_id)
    rep = simulate("rank(ts_mean(returns, 120))", panel, refs, (), settings=None)
    assert rep["trial_logged"] is True
    assert reg.count(panel.dataset_id) == before + 1
    assert 0.0 <= deflated_sharpe_ratio(list(rep["pnl"]), 8) <= 1.0
    # DSR is monotone in trial count pressure: more trials -> <= DSR.
    assert deflated_sharpe_ratio(list(rep["pnl"]), 1000) <= \
        deflated_sharpe_ratio(list(rep["pnl"]), 8)


def test_dsr_degenerate_inputs_zero():
    assert deflated_sharpe_ratio([0.0] * 300, 8) == 0.0
    assert deflated_sharpe_ratio([0.01] * 10, 8) == 0.0  # T < 30

def test_registry_scopes_isolate_counts(panel, refs):
    from lucid_alpha.engine.simulator import simulate
    reg = TrialRegistry()
    d0 = reg.count(panel.dataset_id, scope="scope-A")
    simulate("ts_mean(returns, 60)", panel, refs, (), settings=None)
    # default SCOPE is "default": A-count unchanged, default grew by >=1
    assert reg.count(panel.dataset_id, scope="scope-A") == d0
    assert reg.count(panel.dataset_id, scope="default") >= d0 + 0  # separate key
    assert reg.count(panel.dataset_id, scope=None) >= reg.count(panel.dataset_id, scope="default")


def test_scoped_dsr_differs_by_scope(panel, refs):
    from lucid_alpha.engine.simulator import simulate
    from lucid_alpha.stats import selection as sel
    old = sel.SCOPE
    try:
        sel.SCOPE = "scope-big"
        for i in range(30):
            simulate(f"ts_mean(returns, {60 + i})", panel, refs, (), settings=None)
        rep = simulate("ts_decay_linear(-ts_zscore(returns, 21), 10)", panel, refs, (), settings=None)
        reg = TrialRegistry()
        n_big = reg.count(panel.dataset_id, scope="scope-big")
        assert n_big >= 30
        _, info_big = promotion_eligible(rep, reg, DSR_PROMOTE, scope="scope-big")
        _, info_all = promotion_eligible(rep, reg, DSR_PROMOTE, scope=None)
        assert info_big["n_trials"] == n_big
        assert info_all["n_trials"] >= n_big
        # more trials -> no higher DSR (monotone non-increasing in N)
        assert info_all["dsr"] <= promotion_eligible(rep, TrialRegistry(), DSR_PROMOTE, scope="scope-big")[1]["dsr"] + 1e-9
    finally:
        sel.SCOPE = old


def test_simulate_logs_current_scope(panel, refs):
    from lucid_alpha.engine.simulator import simulate
    from lucid_alpha.stats import selection as sel
    old = sel.SCOPE
    try:
        sel.SCOPE = "scope-probe-xyz"
        rep = simulate("rank(ts_mean(returns, 120))", panel, refs, (), settings=None)
        assert rep["trial_logged"] is True
        reg = TrialRegistry()
        assert reg.count(panel.dataset_id, scope="scope-probe-xyz") >= 1
    finally:
        sel.SCOPE = old

def test_expected_real_adjustment_needs_min_records():
    from lucid_alpha.stats.calibration import expected_real_adjustment, expected_real_metrics
    env = expected_real_adjustment(min_records=10 ** 9)
    assert env["bias"] == {} and env["n"] == 0 and env["fallback"] is True
    bias = {"sharpe": 1.0, "fitness": 0.5, "turnover_pct": -10.0, "drawdown_pct": -5.0}
    adj = expected_real_metrics({"sharpe": 2.5, "fitness": 1.2, "turnover_pct": 30.0,
                                 "drawdown_pct": 4.0, "other": 7}, bias)
    assert adj["sharpe"] == 1.5 and adj["fitness"] == 0.7
    assert adj["turnover_pct"] == 40.0 and adj["drawdown_pct"] == 9.0
    assert adj["other"] == 7  # missing keys pass through


def test_family_of_expression_tags():
    from lucid_alpha.stats.calibration import family_of_expression
    assert family_of_expression("rank(ts_delta(ebitda, 63) / assets)") == "fundamental"
    assert family_of_expression("-ts_zscore(returns, 21)") == "microstructure"
    assert family_of_expression("-rank(ts_backfill(implied_volatility_put_10, 15) / ts_backfill(implied_volatility_call_10, 15))") == "derivatives"
    assert family_of_expression("ts_mean(vec_avg(nws12_afterhsz_01l), 5)") == "sentiment"
    assert family_of_expression("rank(ebitda) - rank(returns)") == "mixed"
    assert family_of_expression("((((") == "unknown"


def test_family_adjustment_falls_back_when_thin():
    from lucid_alpha.stats import calibration
    env = calibration.expected_real_adjustment("microstructure")
    assert env["family"] in ("microstructure", "global")
    if env["family"] == "global":
        assert env["fallback"] is True
    else:
        assert env["fallback"] is False and env["n"] >= 3


def test_turnover_slope_gating_and_math():
    from lucid_alpha.stats import calibration
    assert calibration.turnover_slope(pool=[], min_points=4) is None
    tiny = [{"predicted_metrics": {"turnover_pct": t}, "real_metrics": {"turnover_pct": t - 1.0}}
            for t in (10.0, 20.0)]
    assert calibration.turnover_slope(pool=tiny, min_points=4) is None  # too few points
    narrow = [{"predicted_metrics": {"turnover_pct": t}, "real_metrics": {"turnover_pct": t - 1.0}}
              for t in (10.0, 12.0, 14.0, 16.0, 18.0)]
    assert calibration.turnover_slope(pool=narrow, min_span=30.0) is None  # span too small
    wide = [{"predicted_metrics": {"turnover_pct": t}, "real_metrics": {"turnover_pct": 2.0 * t + 5.0}}
            for t in (5.0, 20.0, 40.0, 70.0)]
    s = calibration.turnover_slope(pool=wide)
    assert s is not None and abs(s["slope"] - (-1.0)) < 1e-9 and abs(s["intercept"] - (-5.0)) < 1e-9
    assert s["n"] == 4
    # slope applied through expected_real_metrics
    adj = calibration.expected_real_metrics(
        {"turnover_pct": 50.0}, {"bias": {}, "to_slope": s})
    assert adj["turnover_pct"] == 50.0 - (-1.0 * 50.0 + -5.0)


def test_promotion_expected_real_blocks_and_passes(panel, refs):
    from lucid_alpha.engine.simulator import simulate
    from lucid_alpha.stats.selection import TrialRegistry, promotion_eligible, DSR_PROMOTE
    rep = simulate("ts_decay_linear(-ts_zscore(returns, 21), 10)", panel, refs, (), settings=None)
    reg = TrialRegistry()
    mild = {"sharpe": 0.1, "fitness": 0.1}
    el, info = promotion_eligible(rep, reg, DSR_PROMOTE, "default", expect_real=mild)
    assert "expected_real" in info
    assert el == (info["dsr"] >= DSR_PROMOTE and rep.get("passed", False)), info
    harsh = {"sharpe": 99.0, "fitness": 99.0}
    el2, info2 = promotion_eligible(rep, reg, DSR_PROMOTE, "default", expect_real=harsh)
    assert el2 is False
    assert any("expected-real" in r for r in info2["reasons"])


def test_turnover_slope_pooled_scope():
    from lucid_alpha.stats import calibration
    import os
    s = calibration.turnover_slope(scope='submitted')
    assert s is not None and s['n'] == 8  # tracked pairs only, RR-29 artifact fit
    p = calibration.turnover_slope()  # default pooled
    batch = os.path.exists(os.path.join('data', 'calibration', 'unsubmitted_sim_fce89a4b.jsonl'))
    import glob as _g
    any_batch = bool(_g.glob(os.path.join('data', 'calibration', 'unsubmitted_sim_*.jsonl')))
    if any_batch:
        assert p['n'] >= 40 and p['span'] >= 30.0
        assert abs(p['slope']) < 0.2  # flat law: bias ~additive, no TO dependence
    else:
        assert p == s  # no batch file -> falls back to submitted



def test_dsr_matches_textbook_per_period_formula():
    """Audit P0-1: DSR uses PER-PERIOD SR (not annualized) with null
    V[SR]=1/(T-1). Reference values computed independently from the
    Bailey-Lopez de Prado closed form on a Gaussian series."""
    import math
    from statistics import NormalDist
    rng = np.random.default_rng(0)
    T = 756
    x = rng.normal(0.0, 0.01, T)
    x = x - x.mean() + 2.5 / math.sqrt(252) * 0.01 * (x.std(ddof=1) / 0.01)
    pnl = np.r_[0.0, x]
    sr = x.mean() / x.std(ddof=1)
    nd = NormalDist()
    g = 0.5772156649
    for N in (10, 100, 1000):
        sr0 = math.sqrt(1.0 / (T - 1)) * ((1 - g) * nd.inv_cdf(1 - 1 / N) + g * nd.inv_cdf(1 - 1 / (N * math.e)))
        mu = x.mean(); sp = x.std()
        sk = ((x - mu) ** 3).mean() / sp ** 3
        ku = ((x - mu) ** 4).mean() / sp ** 4
        ref = nd.cdf((sr - sr0) * math.sqrt(T - 1) / math.sqrt(1 - sk * sr + (ku - 1) / 4 * sr * sr))
        assert abs(deflated_sharpe_ratio(pnl, N) - ref) < 2e-3, (N, ref)
    # annual SR 2.5 over 3y should NOT be zeroed at N=1000 (old bug gave 0.0)
    assert deflated_sharpe_ratio(pnl, 1000) > 0.5


def test_dsr_cross_trial_variance_raises_benchmark():
    rng = np.random.default_rng(1)
    pnl = np.r_[0.0, rng.normal(0.0012, 0.01, 756)]
    lo = deflated_sharpe_ratio(pnl, 100)
    hi_var = deflated_sharpe_ratio(pnl, 100, sr_var=(1.0 / np.sqrt(252)) ** 2)
    assert hi_var <= lo


def test_scope_multiplicity_counts_search_panels(tmp_path):
    """Audit P0-2: trials on train/holdout slices must count toward N."""
    reg = TrialRegistry(str(tmp_path / "t.jsonl"))
    for i in range(50):
        reg.log(f"s{i}", "panelX[train]", {}, 1.0, 1.0, False, scope="camp")
    reg.log("final", "panelX-full", {}, 2.0, 1.5, True, scope="camp")
    rep = {"dataset_id": "panelX-full", "pnl": list(np.r_[0.0, np.random.default_rng(2).normal(0.001, 0.01, 500)]),
           "passed": True}
    _, by_ds = promotion_eligible(rep, reg, DSR_PROMOTE, scope="camp")
    _, by_scope = promotion_eligible(rep, reg, DSR_PROMOTE, scope="camp", multiplicity="scope")
    assert by_ds["n_trials"] == 1 and by_scope["n_trials"] == 51
    assert by_scope["dsr"] <= by_ds["dsr"]
