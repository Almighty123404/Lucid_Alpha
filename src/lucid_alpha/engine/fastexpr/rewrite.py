"""AST utilities: serialisation, traversal, field queries and the structural rewrites used by optimizers."""

from .nodes import Assign, Bin, Call, Field, Neg, Num, WQError
from .parser import _PREC


def _expr(n, parent):
    if isinstance(n, Assign):
        return f"{n.name} = {_expr(n.expr, 0)}"
    if isinstance(n, Num):
        return str(n.v)
    if isinstance(n, Field):
        return n.name
    if isinstance(n, Call):
        return n.name + '(' + ', '.join(_expr(a, 0) for a in n.args) + ')'
    if isinstance(n, Neg):
        s = '-' + _expr(n.x, 7)
        return '(' + s + ')' if 7 < parent else s
    if isinstance(n, Bin):
        p = _PREC[n.op]
        ls = _expr(n.l, p)
        rs = _expr(n.r, p + 1)
        s = f"{ls} {n.op} {rs}"
        return '(' + s + ')' if p < parent else s
    raise WQError(f"Cannot serialize node {type(n).__name__}")


def to_expr(node):
    return _expr(node, 0)


def iter_nodes(node):
    yield node
    if isinstance(node, Assign):
        yield from iter_nodes(node.expr)
    elif isinstance(node, Call):
        for a in node.args:
            yield from iter_nodes(a)
    elif isinstance(node, Bin):
        yield from iter_nodes(node.l)
        yield from iter_nodes(node.r)
    elif isinstance(node, Neg):
        yield from iter_nodes(node.x)


def transform(node, fn):
    if isinstance(node, Assign):
        node = Assign(node.name, transform(node.expr, fn))
    elif isinstance(node, Call):
        node = Call(node.name, [transform(a, fn) for a in node.args])
    elif isinstance(node, Bin):
        node = Bin(node.op, transform(node.l, fn), transform(node.r, fn))
    elif isinstance(node, Neg):
        node = Neg(transform(node.x, fn))
    return fn(node)


def field_names(node):
    return {n.name for n in iter_nodes(node) if isinstance(n, Field)}


def program_to_expr(bindings, final):
    parts = [f"{b.name} = {_expr(b.expr, 0)}" for b in bindings]
    if bindings and isinstance(final, Field) and final.name == bindings[-1].name:
        return '; '.join(parts)
    return '; '.join(parts + [_expr(final, 0)])


def to_source(parsed):
    if isinstance(parsed, tuple) and parsed and parsed[0] == 'program':
        return program_to_expr(parsed[1], parsed[2])
    if isinstance(parsed, tuple) and parsed and parsed[0] == 'single':
        return to_expr(parsed[1])
    return to_expr(parsed)


def program_field_names(bindings, final):
    out = set()
    for b in bindings:
        out |= {n.name for n in iter_nodes(b.expr) if isinstance(n, Field)}
    out |= {n.name for n in iter_nodes(final) if isinstance(n, Field)}
    return out - {b.name for b in bindings}


def backfilled_fields(node):
    out = set()
    for n in iter_nodes(node):
        if isinstance(n, Call) and n.name == 'ts_backfill' and n.args and isinstance(n.args[0], Field):
            out.add(n.args[0].name)
    return out


def has_division(node):
    return any(isinstance(n, Bin) and n.op == '/' for n in iter_nodes(node))


TS_WINDOW_ARG = {'ts_mean': 1, 'ts_std_dev': 1, 'ts_decay_linear': 1, 'ts_delta': 1,
                 'ts_zscore': 1, 'ts_backfill': 1, 'ts_rank': 1, 'ts_covariance': 2,
                 'ts_sum': 1, 'ts_product': 1, 'ts_count_nans': 1, 'ts_av_diff': 1,
                 'ts_scale': 1, 'ts_arg_max': 1, 'ts_arg_min': 1, 'ts_delay': 1,
                 'ts_corr': 2, 'ts_regression': 2, 'ts_quantile': 1,
                 'kth_element': 1, 'last_diff_value': 1, 'ts_std': 1}


def bump_windows(node, factor):
    def fn(n):
        if isinstance(n, Call) and n.name in TS_WINDOW_ARG:
            i = TS_WINDOW_ARG[n.name]
            if i < len(n.args) and isinstance(n.args[i], Num) and isinstance(n.args[i].v, int):
                args = list(n.args)
                args[i] = Num(max(2, int(round(n.args[i].v * factor))))
                return Call(n.name, args)
        return n
    return transform(node, fn)


def add_backfill(node, w=20, sparse_tokens=('nws', 'snt', 'buzz', 'news', 'implied_volatility', 'est')):
    skip = backfilled_fields(node)

    def fn(n):
        if isinstance(n, Field) and n.name not in skip and any(t in n.name for t in sparse_tokens):
            return Call('ts_backfill', [Field(n.name), Num(w)])
        return n
    return transform(node, fn)


def swap_fields(node, mapping):
    def fn(n):
        if isinstance(n, Field) and n.name in mapping:
            return Field(mapping[n.name])
        return n
    return transform(node, fn)


def wrap_ts_rank(node, w=120):
    return Call('ts_rank', [node, Num(w)])


def wrap_decay(node, w=15):
    return Call('ts_decay_linear', [node, Num(w)])


def contains_group_neutralize(node):
    return any(isinstance(n, Call) and n.name == 'group_neutralize' for n in iter_nodes(node))


def wrap_group_neutralize(node, group='industry'):
    if contains_group_neutralize(node):
        return node
    return Call('group_neutralize', [node, Field(group)])


def wrap_ts_delta(node, w=5):
    return Call('ts_delta', [node, Num(w)])


def wrap_trade_when(node, cond=None, exit=-1):
    # cond defaults to a liquidity event: volume > adv20
    if cond is None:
        cond = Bin('>', Field('volume'), Field('adv20'))
    return Call('trade_when', [cond, node, Num(exit)])


def wrap_hump(node, h=0.01):
    return Call('hump', [node, Num(h)])


def wrap_truncate(node, m=0.05):
    return Call('truncate', [node, Num(m)])


def wrap_regression_neut(node, factor='returns'):
    return Call('regression_neut', [node, Field(factor)])
