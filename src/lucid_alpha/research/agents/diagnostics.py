"""Per-component diagnostics and combination justification."""
import numpy as np
from lucid_alpha.engine.fastexpr import (parse, parse_program, to_expr, WQError, field_names, backfilled_fields, has_division,
                      bump_windows, add_backfill, swap_fields, wrap_ts_rank, wrap_decay,
                      wrap_group_neutralize, wrap_ts_delta, contains_group_neutralize,
                      wrap_trade_when, wrap_hump, wrap_truncate, wrap_regression_neut,
                      iter_nodes, Call, Bin, Neg, Field, Num, Assign, Env, eval_node, eval_program)
from lucid_alpha.engine.simulator import simulate, failed_criteria


# ---------------------------------------------------------------------------
# Per-component diagnostic discipline.
# Every candidate building block (a single field, or a single operator applied
# to a single field) must be simulated standalone BEFORE it is combined with
# anything else. Combinations must state a hypothesis, justify add vs multiply,
# and beat the best individual component on evidence.
# ---------------------------------------------------------------------------

def _signal_matrix(expr_str, panel):
    try:
        sig = eval_program(expr_str, Env(panel))
    except WQError:
        return None
    if not (isinstance(sig, np.ndarray) and sig.ndim == 2):
        return None
    return np.where(np.isinf(sig), np.nan, sig).astype(np.float64)


def _coverage_by_year(sig, dates):
    years = dates.astype('datetime64[Y]').astype(int) + 1970
    out = {}
    for y in sorted(set(years.tolist())):
        idx = np.where(years == y)[0]
        longs, shorts = [], []
        for t in idx:
            row = sig[t]
            m = np.isfinite(row)
            if m.sum() < 5:
                continue  # warmup / holiday: no book, not thin coverage
            v = row[m]
            mu = v.mean()
            longs.append(int((v > mu).sum()))
            shorts.append(int((v < mu).sum()))
        if not longs:
            out[int(y)] = {'mean_long': 0.0, 'min_long': 0, 'mean_short': 0.0, 'min_short': 0}
        else:
            out[int(y)] = {
                'mean_long': round(float(np.mean(longs)), 1),
                'min_long': int(np.min(longs)),
                'mean_short': round(float(np.mean(shorts)), 1),
                'min_short': int(np.min(shorts)),
            }
    return out


def _curve_sentence(yearly, overall_sharpe):
    if not yearly:
        return "no yearly data available."
    sh = [y['sharpe'] for y in yearly]
    yrs = [y['year'] for y in yearly]
    if all(s > 0.5 for s in sh) and float(np.std(sh)) < 1.0:
        return f"steady contributor — positive every year ({min(yrs)}–{max(yrs)}), low dispersion."
    if sh[0] == max(sh) and sh[-1] == min(sh) and sh[0] - sh[-1] > 1.0:
        return "front-loaded/decaying — early years strong, fading later; edge may be arbitraged away."
    if all(sh[i] >= sh[i + 1] - 1e-9 for i in range(len(sh) - 1)) and sh[0] - sh[-1] > 0.5:
        return "decaying — monotonic decline year over year."
    if min(sh) < 0 and max(sh) > 1.0:
        return "regime-dependent — strong in some years, negative in others; works only in certain markets."
    if abs(overall_sharpe) < 0.5:
        return "choppy/flat — no persistent direction; noise dominates."
    if sum(1 for s in sh if s > 1.0) == 1 and overall_sharpe > 0.5:
        return "single-year-propped — one good year carries the aggregate; fragile."
    return "mixed — uneven across years without a clean trend."


def diagnose_component(expr_str, panel, refs=(), own_refs=(), settings=None):
    rep = simulate(expr_str, panel, refs, own_refs, settings=settings)
    if rep.get('error'):
        return {'expr': expr_str, 'error': rep['error'], 'keep': False,
                'reason': 'simulation error; discard.'}
    m = rep['metrics']
    yearly = rep.get('yearly_gate', rep.get('yearly', []))
    sig = _signal_matrix(expr_str, panel)
    cov = _coverage_by_year(sig, panel.dates) if sig is not None else {}
    curve = _curve_sentence(yearly, m['sharpe'])
    # Keep rule: discard flat, decaying, or single-year-driven blocks.
    sh = [y['sharpe'] for y in yearly]
    flat = abs(m['sharpe']) < 0.3
    decaying = len(sh) >= 2 and sh[-1] < sh[0] - 1.0 and sh[-1] < 0.5
    single = len(sh) >= 2 and sum(1 for s in sh if s > 1.0) == 1 and max(sh) - sorted(sh)[-2] > 1.5
    thin = False
    thin_year = None
    nuniv = sig.shape[1] if sig is not None else 0
    for y, c in cov.items():
        if c['min_long'] < max(5, nuniv * 0.01) or c['min_short'] < max(5, nuniv * 0.01):
            thin = True
            thin_year = y
            break
    if flat:
        keep, reason = False, "flat (|Sharpe|<0.3) — no edge; discard before combining."
    elif m['sharpe'] < -0.3:
        keep, reason = False, "negative edge as written — discard as-is (a negated version is a different component; diagnose it separately)."
    elif decaying:
        keep, reason = False, "decaying curve — edge fades; discard before combining."
    elif single:
        keep, reason = False, "single-year-propped — fragile; discard before combining."
    elif thin:
        keep = False
        reason = f"thin coverage in {thin_year} (min long/short near universe floor); needs backfill or discard."
    else:
        keep, reason = True, "survives standalone screen; eligible for combining."
    return {'expr': expr_str, 'sharpe': m['sharpe'], 'fitness': m['fitness'],
            'turnover_pct': m['turnover_pct'], 'yearly': yearly, 'coverage': cov,
            'curve': curve, 'keep': keep, 'reason': reason, 'rep': rep}


def _split_top_components(node):
    # Split a top-level combination into its building blocks so each can be
    # diagnosed standalone. Only splits additive/subtractive/multiplicative
    # combinations; anything else is a single component.
    if isinstance(node, Bin) and node.op in ('+', '-'):
        return [to_expr(node.l), to_expr(node.r)]
    if isinstance(node, Bin) and node.op == '*':
        return [to_expr(node.l), to_expr(node.r)]
    return [to_expr(node)]


def combine_with_justification(exprs, op, hypothesis):
    if op not in ('+', '-', '*'):
        raise ValueError("combination op must be one of '+', '-', '*'")
    if op == '*':
        why = ("multiply: hypothesis requires ALL conditions to hold simultaneously "
               "(e.g. good AND cheap AND under-owned); rejected add because either-leg-alone "
               "should not trigger the bet.")
    else:
        why = ("add/subtract: hypothesis is that each leg independently contributes and "
               "either alone still makes economic sense; rejected multiply because no "
               "'all-conditions-at-once' logic is claimed.")
    combo = exprs[0]
    for e in exprs[1:]:
        combo = f"({combo} {op} {e})" if op in ('+', '-') else f"(({combo}) * ({e}))"
    return combo, f"{hypothesis} Operator: {why}"


def compare_combined_vs_individual(combined_rep, individual_reps):
    rows = []
    for d in individual_reps:
        rows.append({'expr': d['expr'][:60], 'sharpe': d.get('sharpe'), 'fitness': d.get('fitness')})
    if combined_rep.get('error'):
        return rows, "combined expression errored; discard combination."
    m = combined_rep['metrics']
    rows.append({'expr': combined_rep['expression'][:60] + '  [COMBINED]',
                 'sharpe': m['sharpe'], 'fitness': m['fitness']})
    best_ind = max([d.get('sharpe', -99) for d in individual_reps] or [-99])
    if m['sharpe'] <= best_ind + 0.05 and m['fitness'] <= max([d.get('fitness', -99) for d in individual_reps] or [-99]) + 0.05:
        verdict = ("combined Sharpe/Fitness not meaningfully better than the best single "
                   "component — combination adds no value; discard, keep the best standalone.")
    else:
        verdict = "combined beats every individual component on evidence; keep combination."
    return rows, verdict
