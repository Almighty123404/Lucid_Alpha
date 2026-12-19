"""The Idea record and expression skeleton/shape helpers."""
from lucid_alpha.engine.fastexpr import (parse, parse_program, to_expr, WQError, field_names, backfilled_fields, has_division,
                      bump_windows, add_backfill, swap_fields, wrap_ts_rank, wrap_decay,
                      wrap_group_neutralize, wrap_ts_delta, contains_group_neutralize,
                      wrap_trade_when, wrap_hump, wrap_truncate, wrap_regression_neut,
                      iter_nodes, Call, Bin, Neg, Field, Num, Assign, Env, eval_node, eval_program)


SPARSE_TOKENS = ('nws', 'snt', 'buzz', 'news', 'implied_volatility', 'est')


SIBLINGS = {
    'implied_volatility_call_10': 'implied_volatility_call_60',
    'implied_volatility_call_60': 'implied_volatility_put_60',
    'implied_volatility_put_10': 'implied_volatility_put_60',
    'implied_volatility_put_60': 'implied_volatility_call_60',
    'nws12_afterhsz_01l': 'buzz',
    'buzz': 'nws12_afterhsz_01l',
    'returns': 'close',
}


class Idea:
    def __init__(self, name, expr, rationale):
        self.name = name
        self.expr = expr
        self.rationale = rationale


# ---------------------------------------------------------------------------
# Audit 2026-09-06, Phase A (items 6/7/3 of the 14-remainder):
# A1 fingerprint/skeleton novelty gate (ports wq-alpha-agent fingerprint idea):
# A2 dimensional-consistency table (Alpha-squared-style pruning);
# A3 parsimony score (GP/AlphaAgent practice: prefer shallower on ties).
# ---------------------------------------------------------------------------

def _skel(node):
    if isinstance(node, Num):
        return '#'
    if isinstance(node, Field):
        return 'F'
    if isinstance(node, Neg):
        return '(-' + _skel(node.x) + ')'
    if isinstance(node, Bin):
        return '(' + _skel(node.l) + node.op + _skel(node.r) + ')'
    if isinstance(node, Call):
        return node.name + '(' + ','.join(_skel(a) for a in node.args) + ')'
    return '?'


def skeleton_of(expr_str):
    """Normalized structural skeleton: numbers -> #, fields -> F.

    Catches param-only duplicates (same skeleton, different literals/fields)
    that exact-string tried-sets miss. Returns None if unparseable.
    """
    try:
        return _skel(parse(expr_str))
    except WQError:
        return None


def window_tuple(expr_str):
    """Sorted int literals in the expression (param vector for dup detection)."""
    try:
        node = parse(expr_str)
    except WQError:
        return ()
    out = []
    for n in iter_nodes(node):
        if isinstance(n, Num) and isinstance(n.v, int):
            out.append(n.v)
    return tuple(sorted(out))


def node_count(expr_str):
    """AST size (parsimony score: fewer nodes = simpler). -1 if unparseable."""
    try:
        return sum(1 for _ in iter_nodes(parse(expr_str)))
    except WQError:
        return -1
