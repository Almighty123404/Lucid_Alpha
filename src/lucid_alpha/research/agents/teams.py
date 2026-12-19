"""Template banks, the Ideator and Optimizer agents and make_teams()."""
import json
import numpy as np
from lucid_alpha.engine.fastexpr import (parse, parse_program, to_expr, WQError, field_names, backfilled_fields, has_division,
                      bump_windows, add_backfill, swap_fields, wrap_ts_rank, wrap_decay,
                      wrap_group_neutralize, wrap_ts_delta, contains_group_neutralize,
                      wrap_trade_when, wrap_hump, wrap_truncate, wrap_regression_neut,
                      iter_nodes, Call, Bin, Neg, Field, Num, Assign, Env, eval_node, eval_program)
from lucid_alpha.engine.simulator import simulate, failed_criteria

from .alignment import alignment_score
from .diagnostics import _split_top_components, compare_combined_vs_individual, diagnose_component
from .dimensions import dimension_check
from .ideas import Idea, SIBLINGS, SPARSE_TOKENS, node_count, skeleton_of, window_tuple


TEAM1_TEMPLATES = [
    ("Sentiment momentum",
     lambda r: f"ts_decay_linear(ts_mean(vec_avg(nws12_afterhsz_01l), {r.choice([3, 5, 8])}), {r.choice([8, 10, 15])})",
     "Persistent news sentiment predicts short-horizon drift; decay smooths the signal and cuts churn."),
    ("Earnings momentum",
     lambda r: f"rank(ts_delta(ebitda, {r.choice([42, 63, 126])}) / assets)",
     "EBITDA improvement relative to the asset base is fundamental momentum that the market underreacts to."),
    ("Leverage short",
     "-rank(ts_backfill(debt, 63) / ts_backfill(assets, 63))",
     "High-leverage firms earn lower risk-adjusted returns; short the top of the leverage distribution."),
    ("Sales momentum",
     lambda r: f"ts_delta(rank(ts_backfill(sales, 63)), {r.choice([42, 63, 126])})",
     "A rising sales rank captures revenue growth surprises before analysts fully revise."),
    ("Margin vs leverage spread",
     "rank(ebitda / sales) - rank(debt / assets)",
     "Quality spread: long profitable low-leverage names, short the reverse; both legs are classic quality factors."),
    ("Buzz intensity reversal",
     lambda r: f"-ts_zscore(vec_avg(nws12_afterhsz_01l), {r.choice([10, 20, 40])})",
     "Extreme spikes in news buzz mark attention-driven overreaction that mean-reverts."),
]


TEAM2_TEMPLATES = [
    ("IV skew premium",
     "-rank(implied_volatility_put_60 - implied_volatility_call_60)",
     "Steep put skew is a fear premium; short names whose skew is rich vs the cross-section."),
    ("Skew ratio short tenor",
     "-ts_backfill(implied_volatility_put_10, 10) / ts_backfill(implied_volatility_call_10, 10)",
     "Put/call IV ratio at short tenor measures crash demand; high ratio predicts underperformance."),
    ("Low volatility anomaly",
     lambda r: f"-ts_zscore(ts_std_dev(returns, {r.choice([10, 20])}), {r.choice([60, 120])})",
     "Low-idio-vol stocks earn positive risk-adjusted returns; short the high-vol tail."),
    ("Volume-weighted reversal",
     lambda r: f"-ts_zscore(returns * volume / ts_mean(volume, 20), {r.choice([3, 5, 10])})",
     "Down-moves on abnormal volume overreact and revert over a few days."),
    ("Short-term reversal",
     lambda r: f"-ts_zscore(returns, {r.choice([3, 5, 10])})",
     "Liquidity-provision edge: recent losers bounce, winners fade."),
    ("IV change reversal",
     lambda r: f"-ts_delta(ts_backfill(implied_volatility_call_10, 10), {r.choice([3, 5])})",
     "IV spikes overshoot realized risk; fading them captures the vol risk premium."),
    ("Price momentum",
     lambda r: f"ts_mean(returns, {r.choice([90, 120, 180])})",
     "Intermediate-horizon momentum drift; classic twelve-minus-one style exposure."),
]


class Ideator:
    def __init__(self, name, role, templates, rng):
        self.name = name
        self.role = role
        self.templates = templates
        self.rng = rng
        self.order = rng.permutation(len(templates))
        self.pointer = 0

    def propose(self, round_no):
        idx = int(self.order[self.pointer % len(self.templates)])
        self.pointer += 1
        name, builder, rationale = self.templates[idx]
        try:
            expr = builder(self.rng)
        except TypeError:
            expr = builder
        return Idea(name, expr, rationale)


def _mini(rep):
    if rep.get('error'):
        return f"ERROR: {rep['error']}"
    m = rep['metrics']
    return (f"sharpe={m['sharpe']:.2f} fitness={m['fitness']:.2f} turnover={m['turnover_pct']:.1f}% "
            f"conc={m['weight_concentration_pct']:.1f}% margin={m.get('margin_bps', 0.0):.1f}bps "
            f"subSharpe={rep['criteria']['subuniverse_sharpe']['value']:.2f} "
            f"corr={rep['criteria']['self_correlation']['value']:.2f}")


def _score(rep, expr=None):
    # Audit Phase A3: 4th element prefers shallower ASTs on exact ties
    # (parsimony pressure against bloat; GP/AlphaAgent practice).
    if rep.get('error'):
        return (-1, -1.0, -1.0, 0)
    nodes = -node_count(expr) if expr else 0
    return (sum(1 for c in rep['criteria'].values() if c['pass']),
            rep['metrics']['fitness'], rep['metrics']['sharpe'], nodes)


class Optimizer:
    def __init__(self, name, role, specialty):
        self.name = name
        self.role = role
        self.specialty = specialty

    @staticmethod
    def _load_lessons():
        """Phase B6: dead-end fix counts keyed (failed-gates, fix-action).

        Written by Competition from failed rounds (reports/lessons.jsonl).
        Missing/corrupt file -> {} (safe default: no filtering).
        """
        out = {}
        from lucid_alpha.core.paths import REPORTS_DIR
        path = str(REPORTS_DIR / 'lessons.jsonl')
        try:
            with open(path) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        e = json.loads(line)
                    except ValueError:
                        continue
                    if not e.get('round_passed'):
                        key = (tuple(e.get('failed', [])), e.get('fix', ''))
                        out[key] = out.get(key, 0) + 1
        except OSError:
            pass
        return out

    def optimize(self, idea, panel, refs, own_refs, max_iter, settings=None):
        log = []
        try:
            node = parse(idea.expr)
        except WQError as e:
            log.append({'iteration': 0, 'action': f"could not parse idea: {e}", 'status': 'abandoned'})
            return idea.expr, {'error': str(e), 'passed': False}, log

        rep = simulate(to_expr(node), panel, refs, own_refs, settings=settings)
        log.append({'iteration': 0, 'action': f"evaluated raw idea '{idea.name}'", 'expr': to_expr(node),
                    'metrics': _mini(rep), 'failed': failed_criteria(rep),
                    'skeleton': skeleton_of(to_expr(node)), 'nodes': node_count(to_expr(node)),
                    'dimensions': dimension_check(to_expr(node)),
                    'alignment': alignment_score(idea.rationale, [to_expr(node)])})
        dim0 = dimension_check(to_expr(node))
        if dim0:
            log.append({'iteration': 0,
                        'action': f"dimension warning (advisory only, simulating anyway): {dim0}"})

        # Per-component diagnostic pass (mandatory before any combination is
        # kept). Decompose top-level add/sub/mul combos and diagnose each
        # block standalone: Sharpe/Fitness/Turnover, year-by-year Sharpe,
        # coverage, and curve shape.
        try:
            comp_exprs = _split_top_components(node)
        except Exception:
            comp_exprs = [to_expr(node)]
        component_diags = []
        if len(comp_exprs) > 1:
            for ce in comp_exprs:
                d = diagnose_component(ce, panel, refs, own_refs, settings)
                component_diags.append(d)
                log.append({'iteration': 0,
                            'action': f"component diagnostic: {ce[:80]}",
                            'metrics': (f"sharpe={d.get('sharpe', float('nan')):.2f} "
                                        f"fitness={d.get('fitness', float('nan')):.2f} "
                                        f"turnover={d.get('turnover_pct', float('nan')):.1f}% "
                                        f"curve=({d.get('curve', '?')}) "
                                        f"keep={d.get('keep')} :: {d.get('reason', '')}"),
                            'failed': [],
                            'component_expr': ce,
                            'component_yearly': d.get('yearly', []),
                            'component_coverage': d.get('coverage', {})})
            # If any leg is flat/decaying/single-year-propped, prefer
            # subtraction: fall back to the best surviving leg before adding
            # more machinery on top of a weak combination.
            survivors = [d for d in component_diags if d.get('keep')]
            if survivors and not rep.get('error'):
                best_leg = max(survivors, key=lambda d: (d.get('sharpe', -99), d.get('fitness', -99)))
                rows, verdict = compare_combined_vs_individual(rep, component_diags)
                log.append({'iteration': 0,
                            'action': f"combined-vs-individual: {verdict}",
                            'metrics': _mini(rep), 'failed': failed_criteria(rep),
                            'comparison': rows})
                if not best_leg['rep'].get('error') and _score(best_leg['rep'], best_leg['expr']) >= _score(rep, to_expr(node)):
                    log.append({'iteration': 0,
                                'action': (f"subtraction preferred: best leg '{best_leg['expr'][:60]}' "
                                           f"scores >= combined; reverting to smaller subset"),
                                'metrics': _mini(best_leg['rep']),
                                'failed': failed_criteria(best_leg['rep'])})
                    node = parse(best_leg['expr'])
                    rep = best_leg['rep']
        else:
            d = diagnose_component(comp_exprs[0], panel, refs, own_refs, settings)
            component_diags = [d]
            log.append({'iteration': 0,
                        'action': f"standalone diagnostic: {d.get('curve', '?')} {d.get('reason', '')}",
                        'metrics': _mini(rep), 'failed': failed_criteria(rep),
                        'component_yearly': d.get('yearly', []),
                        'component_coverage': d.get('coverage', {})})

        tried = {to_expr(node)}
        tried_skeletons = {(skeleton_of(to_expr(node)), window_tuple(to_expr(node)))}
        lessons = self._load_lessons()  # Phase B6: skip repeatedly dead-ended fixes
        best_expr, best_rep = to_expr(node), rep
        last_expr, last_rep = to_expr(node), rep
        diagnosis_counts = {}
        prev_sig = _mini(rep)

        for i in range(1, max_iter + 1):
            if rep.get('passed') or rep.get('error'):
                break
            failed_now = tuple(sorted(failed_criteria(rep)))
            chosen = None
            for f in self._fix_candidates(rep, node):
                if f.get('discouraged'):
                    log.append({'iteration': i, 'rejected_discouraged_pattern': f['action']})
                    continue
                if lessons.get((failed_now, f.get('action', '')), 0) >= 3:
                    log.append({'iteration': i,
                                'rejected_lesson': f"{f['action'][:80]} "
                                                   f"(dead-ended {lessons[(failed_now, f.get('action', ''))]}x "
                                                   f"on {list(failed_now)})"})
                    continue
                cand = f['node']
                sig = to_expr(cand)
                if sig in tried:
                    continue
                # Phase A1: skeleton gate — skip param-only re-sims of an
                # already-simulated (structure, window-vector) pair. Genuine
                # window changes always pass (new vector); only exact
                # structural repeats are blocked.
                skey = (skeleton_of(sig), window_tuple(sig))
                if skey in tried_skeletons:
                    log.append({'iteration': i, 'rejected_skeleton_duplicate': sig[:80]})
                    continue
                # Phase A2: dimensional gate — reject incoherent candidates
                # pre-simulate (Alpha-squared-style pruning). Verified clean
                # on all 13 team templates before enforcing.
                dimv = dimension_check(sig)
                if dimv:
                    log.append({'iteration': i, 'rejected_dimension_violation': dimv,
                                'expr': sig[:80]})
                    continue
                chosen = f
                break
            if chosen is None:
                log.append({'iteration': i, 'action': 'no viable fix remaining', 'status': 'abandoned',
                            'reason': 'all candidate fixes exhausted or previously tried'})
                break
            new_expr = to_expr(chosen['node'])
            tried.add(new_expr)
            tried_skeletons.add((skeleton_of(new_expr), window_tuple(new_expr)))
            node = chosen['node']
            rep = simulate(new_expr, panel, refs, own_refs, settings=settings)
            cur_sig = _mini(rep)
            entry = {'iteration': i, 'diagnosis': chosen['diagnosis'], 'hypothesis': chosen['hypothesis'],
                     'fix': chosen['action'], 'new_expr': new_expr, 'metrics': cur_sig,
                     'failed': failed_criteria(rep), 'nodes': node_count(new_expr)}
            log.append(entry)
            if _score(rep, new_expr) > _score(best_rep, best_expr):
                best_expr, best_rep = new_expr, rep
            last_expr, last_rep = new_expr, rep

            diag_key = chosen['diagnosis']
            if cur_sig == prev_sig:
                diagnosis_counts[diag_key] = diagnosis_counts.get(diag_key, 0) + 1
                if diagnosis_counts[diag_key] >= 1:
                    log.append({'iteration': i, 'action': f"stagnation: '{diag_key[:60]}...' produced unchanged metrics for 2 consecutive iterations — abandoning this fix path",
                                'status': 'stagnated'})
                    break
            else:
                diagnosis_counts.clear()
            prev_sig = cur_sig

        final_expr = last_expr
        final_rep = last_rep
        if _score(best_rep, best_expr) > _score(last_rep, last_expr) and best_rep.get('passed') and not last_rep.get('passed'):
            final_expr, final_rep = best_expr, best_rep

        return final_expr, final_rep, log

    def _fix_candidates(self, rep, node):
        failed = failed_criteria(rep)
        fixes = []
        conc_failed = 'weight_concentration' in failed
        t = rep['metrics']['turnover_pct'] if not rep.get('error') else 0.0

        # Subtraction before addition: if the signal is a combination, try
        # dropping each leg first. A smaller already-diagnosed subset is
        # preferred over new machinery on top of a weak combo.
        if isinstance(node, Bin) and node.op in ('+', '-', '*'):
            for side, label in ((node.l, 'left'), (node.r, 'right')):
                fixes.append({
                    'diagnosis': "Combined signal failing; testing whether a smaller subset already fixes it",
                    'hypothesis': (f"One leg of this '{node.op}' combination may be the source of the failure; "
                                   f"keeping only the {label} leg reverts to an already-diagnosed smaller subset"),
                    'action': f"subtractive fix: dropped one leg, kept {label} leg only",
                    'node': side})

        if conc_failed:
            sparse = {f for f in field_names(node) if any(tok in f for tok in SPARSE_TOKENS)} - backfilled_fields(node)
            if sparse:
                fixes.append({
                    'diagnosis': f"Max single-stock weight {rep['metrics']['weight_concentration_pct']:.1f}% of book on {rep['max_weight_date']} (stock #{rep['max_weight_stock']})",
                    'hypothesis': f"Sparse coverage in {sorted(sparse)[0]} leaves only a handful of covered names on some dates, so the normalized book piles into whatever is covered — {self.specialty}",
                    'action': f"added ts_backfill(..., 20) around sparse fields {sorted(sparse)}",
                    'node': add_backfill(node, 20)})
            if has_division(node):
                fixes.append({
                    'diagnosis': f"Max single-stock weight {rep['metrics']['weight_concentration_pct']:.1f}% of book on {rep['max_weight_date']}",
                    'hypothesis': f"Ratio constructions blow up when a denominator prints a near-zero value (e.g. option IV on an illiquid name), creating outlier weights — {self.specialty}",
                    'action': "wrapped signal in ts_rank(..., 120) to cap cross-sectional outliers",
                    'node': wrap_ts_rank(node, 120)})
            if not contains_group_neutralize(node):
                fixes.append({
                    'diagnosis': f"Max single-stock weight {rep['metrics']['weight_concentration_pct']:.1f}% of book on {rep['max_weight_date']}",
                    'hypothesis': "Sector tilts combined with thin coverage can pile weight into one industry; industry-neutralization re-spreads the book",
                    'action': "wrapped signal in group_neutralize(..., industry)",
                    'node': wrap_group_neutralize(node)})
            fixes.append({
                'diagnosis': f"Max single-stock weight {rep['metrics']['weight_concentration_pct']:.1f}% of book on {rep['max_weight_date']}",
                'hypothesis': "A single name dominates the book; truncate caps single-name signal to 5% so the demean/scale book cannot pile in",
                'action': "wrapped signal in truncate(..., 0.05)",
                'node': wrap_truncate(node, 0.05)})

        if 'turnover' in failed:
            if t > 70.0:
                fixes.append({
                    'diagnosis': f"Turnover {t:.1f}% exceeds the 70% cap",
                    'hypothesis': "Signal updates too quickly day-to-day; doubling smoothing windows roughly halves churn",
                    'action': "doubled all time-series windows",
                    'node': bump_windows(node, 2.0)})
                fixes.append({
                    'diagnosis': f"Turnover {t:.1f}% exceeds the 70% cap",
                    'hypothesis': "Linear decay spreads each day's trade over 15 days, directly cutting turnover without changing the thesis",
                    'action': "wrapped signal in ts_decay_linear(..., 15)",
                    'node': wrap_decay(node, 15)})
                fixes.append({
                    'diagnosis': f"Turnover {t:.1f}% exceeds the 70% cap",
                    'hypothesis': "Re-trading every open wastes turnover; trade_when holds the position and only updates on liquid days (volume > adv20), directly cutting trading days",
                    'action': "wrapped signal in trade_when(volume > adv20, ..., -1)",
                    'node': wrap_trade_when(node)})
                fixes.append({
                    'diagnosis': f"Turnover {t:.1f}% exceeds the 70% cap",
                    'hypothesis': "Small daily wiggles below 1% of book are not worth trading; hump filters them and only rebalances on large moves",
                    'action': "wrapped signal in hump(..., 0.01)",
                    'node': wrap_hump(node, 0.01)})
            else:
                fixes.append({
                    'diagnosis': f"Turnover {t:.1f}% below the 1% floor",
                    'hypothesis': "Signal is too slow to meet minimum participation; shortening windows raises responsiveness",
                    'action': "halved all time-series windows",
                    'node': bump_windows(node, 0.5)})

        if 'subuniverse_sharpe' in failed:
            if not contains_group_neutralize(node):
                fixes.append({
                    'diagnosis': f"Sub-universe Sharpe {rep['criteria']['subuniverse_sharpe']['value']:.2f} below cutoff {rep.get('subuniverse_cutoff', '?')} (S1 0.75-relative) while full-universe Sharpe is {rep['metrics']['sharpe']:.2f}",
                    'hypothesis': "Edge is concentrated in illiquid names or sector bets dominate the liquid subset; industry-neutralization isolates the stock-level signal",
                    'action': "wrapped signal in group_neutralize(..., industry)",
                    'node': wrap_group_neutralize(node)})
            fixes.append({
                    'diagnosis': f"Sub-universe Sharpe {rep['criteria']['subuniverse_sharpe']['value']:.2f} below cutoff {rep.get('subuniverse_cutoff', '?')} (S1 0.75-relative)",
                'hypothesis': "Fast noisy signals degrade in the liquid subset where pricing is efficient; longer windows de-noise",
                'action': "doubled all time-series windows",
                'node': bump_windows(node, 2.0)})

        if 'self_correlation' in failed:
            ref = rep.get('top_corr_ref', 'reference pool')
            refsh = rep.get('top_corr_ref_sharpe', 0.0)
            fixes.append({
                'discouraged': True,
                'action': f"considered wrapping in rank() to reduce correlation with '{ref}' — rejected: discouraged cosmetic pattern; surface-level re-wraps rarely reduce real correlation"})
            sib = swap_fields(node, SIBLINGS)
            if to_expr(sib) != to_expr(node):
                fixes.append({
                    'diagnosis': f"Self-correlation {rep['criteria']['self_correlation']['value']:.2f} with '{ref}' (ref Sharpe {refsh:.2f})",
                    'hypothesis': f"correlation with '{ref}' comes from sharing the same underlying data primitive; moving to a sibling field keeps the economic thesis but changes the data source",
                    'action': f"swapped primary data field to a sibling (e.g. different tenor/field) to decorrelate from '{ref}' while keeping the economic thesis",
                    'node': sib})
            fixes.append({
                'diagnosis': f"Self-correlation {rep['criteria']['self_correlation']['value']:.2f} with '{ref}' (ref Sharpe {refsh:.2f})",
                'hypothesis': "Level signals correlate with popular level factors; expressing the same thesis as change (delta) produces genuinely different positions",
                'action': "wrapped signal in ts_delta(..., 5)",
                'node': wrap_ts_delta(node, 5)})

        if 'sharpe' in failed or 'fitness' in failed:
            yearly = rep.get('yearly_gate', rep.get('yearly', []))
            worst = min(yearly, key=lambda y: y['sharpe']) if yearly else None
            worst_txt = f"weakest year is {worst['year']} (Sharpe {worst['sharpe']:.2f})" if worst else "performance uneven across years"
            sparse = {f for f in field_names(node) if any(tok in f for tok in SPARSE_TOKENS)} - backfilled_fields(node)
            if sparse:
                fixes.append({
                    'diagnosis': f"Sharpe {rep['metrics']['sharpe']:.2f} below 1.25; {worst_txt}",
                    'hypothesis': f"Sparse-coverage days in {sorted(sparse)[0]} inject stale or degenerate signal and drag returns; backfilling stabilizes the book through data outages",
                    'action': f"added ts_backfill(..., 20) around sparse fields {sorted(sparse)}",
                    'node': add_backfill(node, 20)})
            fixes.append({
                'diagnosis': f"Sharpe {rep['metrics']['sharpe']:.2f} below 1.25; {worst_txt}",
                'hypothesis': "Short windows fit noise; a longer lookback trades responsiveness for stability and usually lifts the worst year",
                'action': "doubled all time-series windows",
                'node': bump_windows(node, 2.0)})
            fixes.append({
                'diagnosis': f"Sharpe {rep['metrics']['sharpe']:.2f} below 1.25; {worst_txt}",
                'hypothesis': "Signal may be too slow for the effect; halving windows sharpens timing",
                'action': "halved all time-series windows",
                'node': bump_windows(node, 0.5)})
            sib = swap_fields(node, SIBLINGS)
            if to_expr(sib) != to_expr(node):
                fixes.append({
                    'diagnosis': f"Sharpe {rep['metrics']['sharpe']:.2f} below 1.25; {worst_txt}",
                    'hypothesis': "Primary data source may be weak; a sibling field (other tenor / other dataset) may carry the same thesis with a better signal-to-noise ratio",
                    'action': "swapped primary data field to a sibling",
                    'node': sib})

        return fixes


def make_teams(seed=5):
    rng = np.random.default_rng(seed)
    t1 = Ideator("1A", "Ideator — Sentiment & Fundamentals", TEAM1_TEMPLATES, np.random.default_rng(seed))
    o1 = Optimizer("1B", "Optimizer — Sentiment & Fundamentals",
                   "news and sentiment datasets have the thinnest coverage on low-liquidity dates")
    t2 = Ideator("2A", "Ideator — Microstructure & Volatility", TEAM2_TEMPLATES, np.random.default_rng(seed + 1))
    o2 = Optimizer("2B", "Optimizer — Microstructure & Volatility",
                   "options-implied fields blow up on near-zero IV prints and short-tenor sparsity")
    return [
        {'name': 'Team 1: Sentiment & Fundamentals', 'ideator': t1, 'optimizer': o1, 'id': 'T1'},
        {'name': 'Team 2: Microstructure & Volatility', 'ideator': t2, 'optimizer': o2, 'id': 'T2'},
    ]
