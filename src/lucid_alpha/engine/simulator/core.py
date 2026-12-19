"""simulate(): runs one alpha end to end, applies the frozen gates and logs the trial."""
import json
import warnings
import numpy as np
from lucid_alpha.engine.fastexpr import parse, parse_program, eval_node, eval_program, Env, WQError
from lucid_alpha.core.config import (SimulationSettings, ExecutionSettings, DEFAULT_SETTINGS, DEFAULT_EXECUTION, CUTOFFS as _CFG_CUTOFFS,
                    get_cutoff, subuniverse_cutoff, UNIVERSES)

from .checks import _brain_checks
from .fidelity import _high_fidelity_report
from .metrics import _metrics_from_weights, _period_metrics, _period_splits, _reporting_series, _rolling_self_corr, _yearly
from .portfolio import _apply_decay, _apply_delay, _apply_neutralization, _weights_from_signal
from .universe import _coerce_settings, _eligibility_mask, _signal_from_expr, _universe_mask


# NaN-heavy panels make NumPy emit RuntimeWarnings ("Mean of empty slice",
# divide-by-zero) by design. Silence only those; a blanket filter at import
# hid every warning in the whole process (deprecations included).
warnings.filterwarnings('ignore', category=RuntimeWarning)


def _log_trial(rep, expr_str, st, sharpe, fitness, passed):
    """Append this trial to the lineage registry (backs N_trials / DSR).

    Stores the expression's SHA-256, never its text (public artifacts are
    hash-only). A failed write is recorded on the report instead of being
    swallowed, because promotion silently depends on this log.
    """
    import hashlib
    from lucid_alpha.stats import selection as _sel
    if not _sel.AUTO_LOG:
        return
    try:
        ok = _sel.TrialRegistry().log(
            "sha256:" + hashlib.sha256(str(expr_str).encode("utf-8")).hexdigest(),
            rep['dataset_id'], st.to_dict(), sharpe, fitness, passed)
    except Exception as exc:
        ok = False
        rep['trial_log_error'] = f"{type(exc).__name__}: {exc}"
    rep['trial_logged'] = bool(ok)
    if not ok and 'trial_log_error' not in rep:
        rep['trial_log_error'] = "trial registry write failed (see log)"


# ---------------------------------------------------------------- entry point
def simulate(expr_str, panel, refs=(), own_refs=(), settings=None, cutoffs=None,
             mode="fast_gate", exec_settings=None, gate_period="IS"):
    """Brain-shaped contract: simulate(expression, settings) -> results (Sec 9).

    `panel` carries market data; `settings` is a SimulationSettings/dict.
    `cutoffs` optionally overrides gate thresholds.
    `mode` selects the execution back-end (Phase 2 dual-mode): "fast_gate"
    runs the frozen Brain-proxy math (bit-parity target across upgrades);
    "high_fidelity" additionally computes fills + AC impact + spread costs as
    a DIAGNOSTIC-ONLY lens (rep['high_fidelity']) that never enters gates.
    `exec_settings` is an ExecutionSettings/dict for High-Fidelity mode.
    `gate_period` (audit P0-3): "IS" (default) evaluates every gate on the
    in-sample window only, so the TEST/OS years stay untouched by gating and
    by any optimizer that iterates on `passed`; "FULL" restores the legacy
    full-sample gate. Headline `metrics` stay full-sample for reporting;
    `gate_metrics` holds the numbers the criteria used.
    """
    st = _coerce_settings(settings)
    from lucid_alpha.data.data_gen import validate_panel_provenance
    validate_panel_provenance(panel)
    rep = {'expression': expr_str, 'settings': st.to_dict()}
    rep['dataset_id'] = getattr(panel, 'dataset_id', '') or ''
    rep['trial_logged'] = False
    if str(mode) not in ("fast_gate", "high_fidelity"):
        raise ValueError(f"mode must be fast_gate|high_fidelity, got {mode!r}")
    rep['mode'] = str(mode)
    exec_cfg = dict(DEFAULT_EXECUTION)
    if str(mode) == "high_fidelity" and exec_settings is not None:
        supplied = (exec_settings.to_dict() if hasattr(exec_settings, 'to_dict')
                    else dict(exec_settings))
        exec_cfg.update(ExecutionSettings(**supplied).to_dict())
    if str(gate_period).upper() not in ("IS", "FULL"):
        raise ValueError(f"gate_period must be IS|FULL, got {gate_period!r}")
    verify = str(st.unitHandling).upper() == "VERIFY"
    # stage 3 (computed BEFORE evaluation, audit P1-4): point-in-time
    # universe + pasteurization define each day's cross-section.
    umask = _universe_mask(panel, st.universe)
    cs_mask = umask.copy()
    if str(st.pasteurization).upper() == "ON":
        cs_mask &= _eligibility_mask(panel)
    try:
        sig = _signal_from_expr(expr_str, panel, verify=verify, cs_mask=cs_mask)
    except WQError as e:
        rep.update(error=str(e), passed=False)
        # Errored trials still count toward N_trials (excluding them would
        # understate N and inflate DSR — the documented abuse mode).
        if rep['dataset_id']:
            _log_trial(rep, expr_str, st, 0.0, 0.0, False)
        return rep

    R = panel.fields['returns']
    book = float(get_cutoff("book_size", cutoffs))
    floor = float(get_cutoff("fitness_turnover_floor", cutoffs))
    ann = float(get_cutoff("annualization", cutoffs))

    # stage 3: universe + pasteurization (umask is (T, N) point-in-time)
    sig[~cs_mask] = np.nan

    # stages 4-5. Decay mixes days with different coverage, which breaks
    # group neutrality; re-neutralize the decayed signal (idempotent when
    # coverage is stable) so the traded book is neutral (audit P2).
    sig = _apply_neutralization(sig, panel, st.neutralization)
    sig = _apply_decay(sig, st.decay)
    if st.decay and st.decay > 1:
        sig = _apply_neutralization(sig, panel, st.neutralization)

    # stages 6-9
    W = _weights_from_signal(sig, book_size=book, truncation=st.truncation,
                             nan_handling=st.nanHandling)
    Wd = _apply_delay(W, st.delay)
    cost_bps = float(get_cutoff("cost_bps", cutoffs))
    m = _metrics_from_weights(Wd, R, book_size=book, floor=floor, annualization=ann,
                              cost_bps=cost_bps)
    T_all = Wd.shape[0]
    gwin = _period_splits(T_all)['IS'] if str(gate_period).upper() == "IS" else (0, T_all)
    mg = (m if gwin == (0, T_all) else
          _metrics_from_weights(Wd, R, book_size=book, floor=floor, annualization=ann,
                                cost_bps=cost_bps, window=gwin))

    # sub-universe check (S1 method, audit 2026-09-06 item 1): pasteurize the
    # full-pipeline signal down to sub-universe names, MARKET-neutralize,
    # rescale to book via the standard weight fn, PnL vs sub-universe returns.
    # (Replaces re-running the full pipeline with its own neutralization on
    # restricted columns.) Cutoff is S1-relative: scales with candidate Sharpe.
    subcols = np.asarray(panel.subuniverse, dtype=bool)
    if subcols.shape[0] != sig.shape[1]:
        subcols = np.ones(sig.shape[1], dtype=bool)
    sig_sub = sig.copy()
    sig_sub[:, ~subcols] = np.nan
    sig_sub = _apply_neutralization(sig_sub, panel, "MARKET")
    Wsub = _weights_from_signal(sig_sub, book_size=book,
                                truncation=st.truncation, nan_handling=st.nanHandling)
    Wsub_d = _apply_delay(Wsub, st.delay)
    subsh = _metrics_from_weights(Wsub_d, R, book_size=book, floor=floor,
                                  annualization=ann, window=gwin)['sharpe']
    # Audit P1-2: sizes are the ACTUAL traded breadth (mean daily names with
    # a position in the gate window), not the nominal tier size (3000 for
    # TOP3000 on a 300-name panel made the cutoff ~3x too lenient).
    _a0, _b0 = gwin
    _live = np.abs(W[_a0:_b0]).sum(axis=1) > 1e-12
    _alpha_n = float((W[_a0:_b0][_live] != 0).sum(axis=1).mean()) if _live.any() else float(sig.shape[1])
    _live_s = np.abs(Wsub[_a0:_b0]).sum(axis=1) > 1e-12
    _sub_n = float((Wsub[_a0:_b0][_live_s] != 0).sum(axis=1).mean()) if _live_s.any() else float(subcols.sum())
    sub_cut = subuniverse_cutoff(_sub_n, alpha_size=max(_alpha_n, 1.0),
                                 alpha_sharpe=mg['sharpe'], overrides=cutoffs)

    # self-correlation (audit 2026-09-06 item 8): gate on rolling 4Y window on
    # daily changes vs reference pool (S1 official-doc scrape + DeepWiki +
    # skill README outrank the older 2Y seminar-notes value); 2Y reported as
    # transition info only. Item 9: escape must beat EVERY ref above cutoff.
    allrefs = [(r['name'], r['pnl'], r['sharpe']) for r in refs]
    allrefs += [(f"{r.get('team', 'own')}:{r['name']}", r['pnl'], r['sharpe']) for r in own_refs]
    maxcorr4, best4, best4_n = 0.0, None, 0
    maxcorr2, best2, best2_n = 0.0, None, 0
    _gb = gwin[1]
    _cand = m['pnl'][:_gb]
    _trim = lambda r: np.asarray(r)[:_gb] if len(r) == len(m['pnl']) else np.asarray(r)
    for name, rpnl, rsh in allrefs:
        c4, n4 = _rolling_self_corr(_cand, _trim(rpnl), 4.0, ann)
        c2, n2 = _rolling_self_corr(_cand, _trim(rpnl), 2.0, ann)
        if abs(c4) > maxcorr4:
            maxcorr4, best4, best4_n = abs(c4), (name, rsh, c4), n4
        if abs(c2) > maxcorr2:
            maxcorr2, best2, best2_n = abs(c2), (name, rsh, c2), n2

    corr_max = float(get_cutoff("self_corr_max", cutoffs))
    improve = float(get_cutoff("corr_sharpe_improve", cutoffs))
    corr_pass = True
    corr_detail = None
    if best4 is not None and maxcorr4 >= corr_max:
        blockers = []
        for name, rpnl, rsh in allrefs:
            c4, n4 = _rolling_self_corr(_cand, _trim(rpnl), 4.0, ann)
            if abs(c4) >= corr_max:
                ratio = (mg['sharpe'] / rsh) if rsh else 0.0
                ok = bool(mg['sharpe'] >= improve * rsh)
                blockers.append({'ref': name, 'ref_sharpe': round(float(rsh), 4),
                                 'corr': round(float(c4), 4), 'ratio': round(float(ratio), 4),
                                 'pass': ok, 'window_days': int(n4)})
                corr_pass = corr_pass and ok
        corr_detail = {'required_ratio': improve, 'window': '4Y',
                       'candidate_sharpe': round(float(mg['sharpe']), 4),
                       'blockers': blockers}

    mi = mg['max_weight_pos']
    maxw = mg['weight_concentration_pct']
    maxw_date = str(panel.dates[mi[0]])
    t = mg['turnover_pct'] / 100.0
    sharpe_min = float(get_cutoff("sharpe_min", cutoffs))
    fitness_min = float(get_cutoff("fitness_min", cutoffs))
    to_min = float(get_cutoff("turnover_min", cutoffs))
    to_max = float(get_cutoff("turnover_max", cutoffs))
    conc_max = float(get_cutoff("weight_conc_max", cutoffs))

    criteria = {
        'sharpe': {'value': round(mg['sharpe'], 4), 'requirement': f"> {sharpe_min}", 'pass': bool(mg['sharpe'] > sharpe_min)},
        'fitness': {'value': round(mg['fitness'], 4), 'requirement': f"> {fitness_min}", 'pass': bool(mg['fitness'] > fitness_min)},
        'turnover': {'value': round(mg['turnover_pct'], 2), 'requirement': f"{to_min * 100:.0f}%-{to_max * 100:.0f}%", 'pass': bool(to_min <= t <= to_max)},
        'weight_concentration': {'value': round(maxw, 2), 'requirement': f"<= {conc_max * 100:.0f}%", 'pass': bool(maxw / 100.0 <= conc_max)},
        'subuniverse_sharpe': {'value': round(subsh, 4), 'requirement': f"> {round(sub_cut, 4)} (0.75*sqrt(sub/alpha)*alpha_Sharpe)", 'pass': bool(subsh > sub_cut)},
        'self_correlation': {'value': round(maxcorr4, 4), 'requirement': f"< {corr_max} (4Y) or Sharpe >= {improve:.2f}x EVERY correlated ref", 'pass': bool(corr_pass),
                             'evaluated': bool(allrefs)},
    }
    # Without any reference PnL the self-correlation gate cannot be computed;
    # say so explicitly instead of reporting a silent pass.
    rep['unevaluated_gates'] = [] if allrefs else ['self_correlation']
    if not allrefs:
        criteria['self_correlation']['requirement'] = "NOT EVALUATED (no reference pool supplied)"
    if best4 is not None:
        rep['top_corr_ref'] = best4[0]
        rep['top_corr_ref_sharpe'] = round(float(best4[1]), 4)
        rep['top_corr_signed'] = round(float(best4[2]), 4)
        rep['top_corr_window_days'] = int(best4_n)
        rep['top_corr_window'] = '4Y'
    if best2 is not None:
        rep['self_corr_2y'] = round(maxcorr2, 4)
        rep['self_corr_2y_ref'] = best2[0]
        rep['self_corr_2y_signed'] = round(float(best2[2]), 4)
    if corr_detail is not None:
        rep['self_corr_detail'] = corr_detail

    top_w = []
    for tw in mg['top_weights']:
        top_w.append({'date': str(panel.dates[tw['date_idx']]), 'stock': tw['stock'],
                      'weight_pct': tw['weight_pct']})

    rep.update({
        # Decision metrics = the gate window (IS by default, like Brain's
        # headline IS stats). Optimizers, agents and GP read `metrics`, so
        # TEST/OS stay out of every selection loop (audit P0-3).
        # Full-sample numbers remain available as `metrics_full`.
        'metrics': {k: round(v, 4) for k, v in mg.items()
                    if isinstance(v, float)},
        'metrics_full': {k: round(v, 4) for k, v in m.items()
                         if isinstance(v, float)},
        'yearly_gate': _yearly(m['pnl'][:gwin[1]], Wd[:gwin[1]], panel.dates[:gwin[1]],
                               book, floor, ann),
        'criteria': criteria,
        'yearly': _yearly(m['pnl'], Wd, panel.dates, book, floor, ann),
        'periods': _period_metrics(m['pnl'], Wd, panel.dates, book, floor, ann, R=R),
        'gate_window': {'period': str(gate_period).upper(),
                        'start': str(panel.dates[gwin[0]]),
                        'end': str(panel.dates[gwin[1] - 1]),
                        'n_days': int(gwin[1] - gwin[0])},
        'gate_metrics': {k: round(v, 4) for k, v in mg.items()
                         if isinstance(v, float)},
        'subuniverse_cutoff': round(sub_cut, 4),
        'max_weight_date': maxw_date,
        'max_weight_stock': mi[1],
        'max_weight_dates': top_w,
        'passed': bool(all(c['pass'] for c in criteria.values())),
        'pnl': m['pnl'],
        '_report': _reporting_series(panel, Wd, m['pnl'], book, cost_bps),
    })
    try:
        rep['brain_checks'] = _brain_checks(sig, W, Wd, R, panel, cs_mask, st, gwin, mg,
                                            book, floor, ann, cutoffs)
    except Exception as e:  # diagnostics must never break a simulation
        rep['brain_checks'] = {'_error': f"{type(e).__name__}: {e}"}
    caveats = getattr(panel, 'data_caveats', None)
    if caveats:
        rep['data_caveats'] = list(caveats)
    # Core Operational Invariant 2 — STRICT LINEAGE: log this completed trial
    # (error trials were already logged above; log here exactly once).
    dsid = rep['dataset_id']
    if dsid and not rep['trial_logged']:
        _log_trial(rep, expr_str, st, mg['sharpe'], mg['fitness'], rep['passed'])
    # Phase 2 dual-mode: High-Fidelity lens shares the Fast-Gate front-end
    # (same Wd order intent) and adds fills + impact + spread diagnostics.
    # Diagnostic-only: criteria/gates above are untouched in both modes.
    if str(mode) == "high_fidelity":
        rep['high_fidelity'] = _high_fidelity_report(
            Wd, R, panel.fields.get('adv20', None), exec_cfg,
            borrow_fee=panel.fields.get('borrow_fee'),
            book_size=book, annualization=ann)
        rep['exec_settings'] = {k: exec_cfg[k] for k in sorted(exec_cfg)}
    # Risk lens (Haugh Ch.2): VaR/ES reporting next to Sharpe metrics.
    # Diagnostic-only like the cost lens — never enters gates/fitness.
    try:
        from lucid_alpha.models import risk as _risk
        rr = _risk.risk_report(m['pnl'])
        _cond = _risk.conditional_risk(m['pnl'])
        _ok = np.isfinite(_cond['t_es'])
        rr['cond_t_es_latest'] = float(_cond['t_es'][_ok][-1]) if _ok.any() else float('nan')
        rr['cond_hist_es_latest'] = float(_cond['hist_es'][_ok][-1]) if _ok.any() else float('nan')
        rr['exceedance'] = _risk.exceedance_backtest(m['pnl'], _cond['hist_var'])
        rep['risk'] = rr
    except Exception as exc:  # diagnostic-only lens: never fails the run
        rep['risk_error'] = f"{type(exc).__name__}: {exc}"
    return rep


def failed_criteria(rep):
    if rep.get('error'):
        return ['parse_error']
    return [k for k, v in rep['criteria'].items() if not v['pass']]


def save_report(rep, path):
    slim = {k: v for k, v in rep.items() if k != 'pnl' and not str(k).startswith('_')}
    with open(path, 'w') as f:
        json.dump(slim, f, indent=2, default=str)


def save_json(obj, path):
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2, default=str)
