"""Economic-alignment scoring and template family balance."""
from lucid_alpha.engine.fastexpr import (parse, parse_program, to_expr, WQError, field_names, backfilled_fields, has_division,
                      bump_windows, add_backfill, swap_fields, wrap_ts_rank, wrap_decay,
                      wrap_group_neutralize, wrap_ts_delta, contains_group_neutralize,
                      wrap_trade_when, wrap_hump, wrap_truncate, wrap_regression_neut,
                      iter_nodes, Call, Bin, Neg, Field, Num, Assign, Env, eval_node, eval_program)


# Phase B7: hypothesis-leg alignment scoring (AlphaAgent-style, rule-based v1).
# Advisory only: fraction of identifiable legs whose data family is named in
# the hypothesis text. Families inferred from field tokens per leg.
ALIGN_KEYWORDS = {
    'sentiment': ('sentiment', 'news', 'buzz', 'media', 'attention', 'nws', 'story', 'headline'),
    'fundamental': ('earning', 'ebitda', 'margin', 'profit', 'sales', 'revenue',
                    'leverage', 'debt', 'quality', 'fundamental', 'cash', 'asset',
                    'estimate', 'revision', 'analyst'),
    'microstructure': ('reversal', 'volume', 'liquidity', 'microstructure', 'turnover',
                       'mean-reversion', 'mean reversion', 'short-term', 'loser', 'bounce'),
    'derivatives': ('option', 'iv ', 'iv-', 'skew', 'put', 'call', 'fear', 'crash',
                    'volatility', 'vol ', 'implied', 'derivative'),
    'momentum': ('momentum', 'trend', 'drift', 'persistence', 'continuation'),
}


FIELD_FAMILY_TOKENS = {
    'sentiment': ('nws', 'snt', 'buzz', 'news'),
    'fundamental': ('ebitda', 'ebit', 'sales', 'debt', 'assets', 'liabilit', 'est',
                    'cogs', 'gross_profit', 'income', 'expense', 'eps', 'equity',
                    'cash', 'retained', 'goodwill', 'working_capital',
                    'capex', 'dividends', 'tax', 'margin', 'revenue', 'fcf',
                    'ocf', 'analyst', 'recommendation', 'surprise', 'segment',
                    'ni', 'total_debt'),
    'microstructure': ('returns', 'close', 'open', 'high', 'low', 'volume', 'adv20', 'cap',
                       'vwap', 'shares_out', 'short_interest', 'days_to_cover',
                       'borrow_fee', 'insider', 'intraday'),
    'derivatives': ('implied_volatility', 'iv_', 'hv_', 'historical', 'put_call', 'pcr',
                    'opt_open', 'skew', 'option'),
}


def _leg_family(leg_expr):
    # Longest-match voting: each field votes once, for the family owning its
    # longest matching token. Prevents substring collisions ('cap' ⊂ 'capex',
    # 'open' ⊂ 'opt_open_interest') from double-counting across families.
    try:
        names = {n.name for n in iter_nodes(parse(leg_expr)) if isinstance(n, Field)}
    except WQError:
        return None
    scores = {}
    for nm in names:
        best, bestlen = [], -1
        for fam, toks in FIELD_FAMILY_TOKENS.items():
            ml = max((len(t) for t in toks if t in nm), default=-1)
            if ml > bestlen:
                best, bestlen = [fam], ml
            elif ml == bestlen and ml >= 0:
                best.append(fam)
        for fam in best:
            scores[fam] = scores.get(fam, 0) + 1
    if not scores:
        return None
    return max(scores, key=lambda f: scores[f])


def alignment_score(hypothesis, leg_exprs):
    """Fraction of identifiable legs covered by the hypothesis (None if none).

    Advisory metric only — never gates. A low score means the story does not
    name the data it trades; a high score does not mean the story is true.
    """
    hy = (hypothesis or '').lower()
    fams = [_leg_family(le) for le in leg_exprs]
    fams = [f for f in fams if f is not None]
    if not fams:
        return None
    hit = sum(1 for f in fams
              if any(kw in hy for kw in ALIGN_KEYWORDS.get(f, (f,))))
    return round(hit / len(fams), 3)


def template_family_balance(templates, seed=0):
    """Count data families across one sampled instance per template.

    Advisory (ChenNachuan field-sampling balancer): when the pool exceeds ~20
    templates, price-volume families tend to dominate search; balance with
    Log+MinMax+Softmax sampling. Below that threshold the balancer stays
    dormant — reported, not enforced.
    """
    import numpy as _np
    rng = _np.random.default_rng(seed)
    counts = {}
    for name, builder, rationale in templates:
        try:
            expr = builder(rng)
        except TypeError:
            expr = builder
        fam = _leg_family(expr) or 'unknown'
        counts[fam] = counts.get(fam, 0) + 1
    total = sum(counts.values())
    return {'counts': counts, 'total': total,
            'balancer': 'active' if total > 20 else 'dormant (<=20 templates)'}
