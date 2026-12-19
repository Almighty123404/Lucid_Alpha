"""Regression tests for the 2026-12 quant audit fixes (P0-3 .. P2).

Each test pins one finding so it cannot silently return.
"""
import numpy as np
import pytest

from lucid_alpha.engine.fastexpr import eval_program, Env
from lucid_alpha.engine.simulator import simulate, _universe_mask, _metrics_from_weights


def test_gates_use_in_sample_window_only(med_panel):
    rep = simulate("rank(-ts_delta(close, 5))", med_panel)
    gw = rep["gate_window"]
    assert gw["period"] == "IS"
    T = len(med_panel.dates)
    assert gw["n_days"] == T - 2 * 252  # IS excludes TEST and OS
    assert rep["criteria"]["sharpe"]["value"] == pytest.approx(rep["gate_metrics"]["sharpe"], abs=1e-4)
    assert rep["criteria"]["sharpe"]["value"] == pytest.approx(rep["periods"]["IS"]["sharpe"], abs=1e-3)
    legacy = simulate("rank(-ts_delta(close, 5))", med_panel, gate_period="FULL")
    assert legacy["criteria"]["sharpe"]["value"] == pytest.approx(legacy["metrics"]["sharpe"], abs=1e-4)


def test_cost_drag_is_on_invested_capital(panel):
    rep = simulate("-ts_zscore(returns, 21)", panel)
    m = rep["metrics"]
    # daily traded = turnover * book; invested = book/2 -> 2x turnover * bps
    expect = m["turnover_pct"] / 100.0 * 2.0 * 252 * 10e-4 * 100.0
    assert m["cost_drag_pct"] == pytest.approx(expect, rel=1e-3)


def test_metrics_skip_warmup_days():
    T, N = 100, 10
    rng = np.random.default_rng(0)
    R = rng.normal(0, 0.01, (T, N))
    Wd = np.zeros((T, N))
    Wd[40:, :5] = 0.1
    Wd[40:, 5:] = -0.1
    m = _metrics_from_weights(Wd, R)
    assert m["n_days"] == T - 41          # PnL days 41..99 only
    assert m["live_start_idx"] == 41
    assert m["turnover_pct"] == pytest.approx(0.0)  # entry trade excluded


def test_drawdown_counts_loss_from_inception():
    T, N = 50, 2
    R = np.zeros((T, N))
    R[1, 0] = -0.02  # first live day loses
    Wd = np.zeros((T, N)); Wd[:, 0] = 0.5; Wd[:, 1] = -0.5
    m = _metrics_from_weights(Wd, R)
    assert m["drawdown_pct"] == pytest.approx(0.01 / 0.5 * 100.0)


def test_subuniverse_cutoff_uses_actual_breadth(med_panel):
    rep = simulate("rank(ts_mean(returns, 120))", med_panel)
    s = rep["gate_metrics"]["sharpe"]
    if s > 0:
        # 50% sub-universe of a ~200-name book: ratio ~0.75*sqrt(0.5), not sqrt(sub/3000)
        assert rep["subuniverse_cutoff"] / s > 0.4
    assert rep["subuniverse_cutoff"] >= 0.0


def test_delisted_names_lose_liquidity_and_universe_slot(med_panel):
    c = med_panel.fields["close"]
    dead = ~np.isfinite(c[-1])
    assert dead.any()
    assert not np.isfinite(med_panel.fields["adv20"][-1, dead]).any()
    assert not np.isfinite(med_panel.fields["cap"][-1, dead]).any()
    from lucid_alpha.engine import simulator
    simulator.UNIVERSES.setdefault("TOP100", {"size": 100})
    um = _universe_mask(med_panel, "TOP100")
    assert not um[-1, dead].any()


def test_cross_section_restricted_to_universe(panel):
    T, N = panel.fields["returns"].shape
    mask = np.ones((T, N), dtype=bool)
    mask[:, : N // 2] = False
    r = eval_program("rank(close)", Env(panel, cs_mask=mask))
    assert np.isnan(r[:, : N // 2]).all()
    row = r[-1, N // 2:]
    assert np.nanmin(row) == 0.0 and np.nanmax(row) == 1.0


def test_rank_ties_get_average_rank(panel):
    r = eval_program("rank(sign(returns))", Env(panel))
    x = np.sign(panel.fields["returns"][100])
    row = r[100]
    for v in (-1.0, 1.0):
        sel = (x == v) & np.isfinite(row)
        if sel.sum() > 1:
            assert np.unique(row[sel]).size == 1


def test_quantile_extremes_are_not_six_sigma(panel):
    q = eval_program("quantile(close)", Env(panel))
    k = np.isfinite(q[-1]).sum()
    assert np.nanmax(np.abs(q[-1])) < 4.0
    from statistics import NormalDist
    assert np.nanmax(q[-1]) == pytest.approx(NormalDist().inv_cdf((k - 0.5) / k), abs=1e-3)


def test_group_vector_neut_with_matrix_group(panel):
    env = Env(panel)
    out = eval_program("group_vector_neut(returns, cap, bucket(cap, 5))", env)
    x = panel.fields["returns"]
    assert not np.allclose(np.nan_to_num(out), np.nan_to_num(x))
    f = panel.fields["cap"]; g = eval_program("bucket(cap, 5)", env)
    t = 50
    for val in np.unique(g[t][np.isfinite(g[t])]):
        cols = (g[t] == val) & np.isfinite(out[t]) & np.isfinite(f[t])
        assert abs(float((out[t, cols] * f[t, cols]).sum())) < 1e-6 * max(1.0, float(np.abs(f[t, cols]).sum()))


def test_ts_rank_spans_zero_to_one(panel):
    tr = eval_program("ts_rank(close, 10)", Env(panel))
    assert np.nanmax(tr) == pytest.approx(1.0)
    assert np.nanmin(tr) == pytest.approx(0.0)


def test_infix_and_propagates_nan(panel):
    out = eval_program("(returns > 0) & is_nan(implied_volatility_call_10) + implied_volatility_call_10", Env(panel))
    iv = panel.fields["implied_volatility_call_10"]
    assert np.isnan(out[~np.isfinite(iv)]).all()


def test_group_backfill_uses_lookback_window(panel):
    out = eval_program("group_backfill(implied_volatility_call_10, industry, 5)", Env(panel))
    iv = panel.fields["implied_volatility_call_10"]
    assert np.isfinite(out[np.isfinite(iv)]).all()
    assert np.isfinite(out).mean() > np.isfinite(iv).mean()


def test_null_panel_has_no_edges_and_is_labelled():
    from lucid_alpha.data.data_gen import generate
    a = generate(seed=3, n_stocks=60, start="2020-01-01", end="2020-12-31")
    b = generate(seed=3, n_stocks=60, start="2020-01-01", end="2020-12-31", edge_scale=0.0)
    assert a.dataset_id != b.dataset_id
    assert "NULL" in b.data_caveats[0] and "SYNTHETIC" in a.data_caveats[0]
    rep = simulate("rank(close)", b)
    assert rep["data_caveats"] == b.data_caveats


def test_brain_check_diagnostics_never_gate(med_panel):
    rep = simulate("rank(-ts_delta(close, 5))", med_panel)
    bc = rep["brain_checks"]
    for k in ("LOW_2Y_SHARPE", "IS_LADDER_SHARPE", "LOW_RETURNS",
              "LOW_ROBUST_UNIVERSE_SHARPE", "LOW_ROBUST_UNIVERSE_RETURNS"):
        assert k in bc, k
    assert bc["IS_LADDER_SHARPE"]["value"] == min(r["sharpe"] for r in bc["IS_LADDER_SHARPE"]["rungs"])
    assert bc["LOW_RETURNS"]["value"] == pytest.approx(rep["metrics"]["returns_pct"], abs=1e-3)
    assert bc["LOW_RETURNS"]["cutoff"] == 8.0           # BRAIN 0.08, in percent
    assert bc["LOW_2Y_SHARPE"]["cutoff"] == 1.58        # user's account default
    assert bc["LOW_ROBUST_UNIVERSE_SHARPE"]["cutoff"] == pytest.approx(
        0.40 * rep["metrics"]["sharpe"], abs=1e-3)
    chn = simulate("rank(-ts_delta(close, 5))", med_panel, settings={"region": "CHN"})
    assert chn["brain_checks"]["LOW_2Y_SHARPE"]["cutoff"] == 2.07
    assert chn["brain_checks"]["IS_LADDER_SHARPE"]["cutoff"] == 2.02
    strict = simulate("rank(-ts_delta(close, 5))", med_panel,
                      cutoffs={"brain_2y_sharpe_min": 99.0, "brain_returns_min_pct": 999.0})
    assert strict["brain_checks"]["LOW_2Y_SHARPE"]["pass"] is False
    assert strict["brain_checks"]["LOW_RETURNS"]["pass"] is False
    assert strict["passed"] == rep["passed"]  # diagnostics never change the verdict
