"""Evaluation environment, value types, unit checks, the OPERATORS registry and eval_node / eval_program."""
import numpy as np

from .nodes import Bin, Call, Field, Neg, Num, WQError
from .parser import _split_top_level, parse_program


def eval_program(s, env):
    bindings, final = parse_program(s)
    scope = {}
    out = None
    for b in bindings:
        out = _eval_with_scope(b.expr, env, scope)
        scope[b.name] = out
    if final is not None and not (len(bindings) and isinstance(final, Field)
                                  and final.name == bindings[-1].name
                                  and len(_split_top_level(s)) == len(bindings)):
        # final bare expression distinct from trailing assignment target
        out = _eval_with_scope(final, env, scope)
    return out


def _eval_with_scope(node, env, scope):
    if not scope:
        return eval_node(node, env)
    scoped = Env(env.panel, verify_units=getattr(env, 'verify_units', True),
                 locals={**getattr(env, 'locals', {}), **scope},
                 cs_mask=getattr(env, 'cs_mask', None))
    return eval_node(node, scoped)


class GroupVal:
    def __init__(self, arr):
        self.arr = arr


class VectorVal:
    def __init__(self, parts):
        self.parts = parts


class Env:
    def __init__(self, panel, verify_units=True, locals=None, cs_mask=None):
        self.panel = panel
        # Optional (T,N) bool: point-in-time tradable universe. Cross-sectional
        # operators only see names inside it (audit P1-4); None = all names.
        self.cs_mask = cs_mask
        # Sec 2.6 unitHandling: VERIFY=True raises structured unit errors;
        # OFF=False coerces leniently instead of raising.
        self.verify_units = verify_units
        self.locals = dict(locals) if locals else {}


def _field(name, env):
    if name in getattr(env, 'locals', {}):
        return env.locals[name]
    if name in env.panel.vector_fields:
        return VectorVal(env.panel.vector_fields[name])
    if name in env.panel.fields:
        return env.panel.fields[name]
    if name in env.panel.groups:
        return GroupVal(env.panel.groups[name])
    if name == 'nan':
        return float('nan')
    raise WQError(f"Unknown field or identifier '{name}'")


def _need_matrix(x, fname, env=None):
    if isinstance(x, np.ndarray) and x.ndim == 2:
        return x.astype(np.float64, copy=False)
    if env is not None and not env.verify_units:
        # unitHandling=OFF: lenient coercion instead of structured error.
        if isinstance(x, (int, float)):
            T, N = env.panel.fields['returns'].shape
            return np.full((T, N), float(x))
        return np.full_like(env.panel.fields['returns'], np.nan)
    kind = ('scalar' if isinstance(x, (int, float)) else
            'Group' if isinstance(x, GroupVal) else
            'Vector' if isinstance(x, VectorVal) else type(x).__name__)
    raise WQError(f"Incompatible unit for input of '{fname}', expected Unit[Matrix], got Unit[{kind}]")


def _need_group(x, fname, env=None):
    if isinstance(x, GroupVal):
        return x
    if env is not None and not env.verify_units:
        return None
    kind = ('Matrix' if isinstance(x, np.ndarray) and x.ndim == 2 else
            'scalar' if isinstance(x, (int, float)) else
            'Vector' if isinstance(x, VectorVal) else type(x).__name__)
    raise WQError(f"Incompatible unit for input of '{fname}', expected Unit[Group], got Unit[{kind}]")


def _need_window(node, fname, idx=1):
    if idx < len(node.args) and isinstance(node.args[idx], Num) and isinstance(node.args[idx].v, int) and node.args[idx].v >= 1:
        return node.args[idx].v
    got = node.args[idx].v if idx < len(node.args) and isinstance(node.args[idx], Num) else '?'
    raise WQError(f"Window for '{fname}' must be a positive integer literal, got '{got}'")


def _arity(name, ev, lo, hi=None):
    hi = lo if hi is None else hi
    if not (lo <= len(ev) <= hi):
        raise WQError(f"Invalid number of arguments for '{name}': got {len(ev)}, expected {lo if lo == hi else f'{lo}-{hi}'}")


def _arith(op, a, b, opname):
    if isinstance(a, (GroupVal, VectorVal)) or isinstance(b, (GroupVal, VectorVal)):
        raise WQError(f"Incompatible unit for input of '{opname}', expected Unit[Matrix]")
    a, b = np.asarray(a), np.asarray(b)
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        if op == '+':
            r = a + b
        elif op == '-':
            r = a - b
        elif op == '*':
            r = a * b
        elif op == '/':
            r = a / b
        else:
            r = np.power(a, b)
    if isinstance(r, np.ndarray) and r.ndim:
        r = np.where(np.isinf(r), np.nan, r).astype(np.float64)
    else:
        r = float(r)
        if not np.isfinite(r):
            r = float('nan')
    return r


def _compare(op, a, b, opname):
    if isinstance(a, (GroupVal, VectorVal)) or isinstance(b, (GroupVal, VectorVal)):
        raise WQError(f"Incompatible unit for input of '{opname}', expected Unit[Matrix]")
    with np.errstate(invalid='ignore'):
        if op == '<':
            r = a < b
        elif op == '>':
            r = a > b
        elif op == '<=':
            r = a <= b
        elif op == '>=':
            r = a >= b
        elif op == '==':
            r = a == b
        else:
            r = a != b
    # np.asarray (not .astype): scalar-vs-scalar comparisons yield Python
    # bools, which have no astype (found via ternary degeneracy audit).
    r = np.asarray(r, dtype=np.float64)
    if isinstance(a, np.ndarray):
        r[np.isnan(a)] = np.nan
    if isinstance(b, np.ndarray):
        r[np.isnan(b)] = np.nan
    return r


def _boolify(x):
    if isinstance(x, np.ndarray):
        return np.isfinite(x) & (x != 0)
    if isinstance(x, float):
        return np.isfinite(x) and x != 0
    return bool(x)


def _cs(x, env):
    """Restrict a matrix to the cross-sectional universe (audit P1-4)."""
    mask = getattr(env, 'cs_mask', None) if env is not None else None
    if mask is None or not isinstance(x, np.ndarray) or x.ndim != 2 or mask.shape != x.shape:
        return x
    return np.where(mask, x, np.nan)


def _group_apply(x, g_arr_1d_or_2d, fn, t=None):
    # Row-wise grouped apply. g may be 1D static (N,) or 2D dynamic (T,N).
    # fn(sub_1d, mask_1d) -> out_1d for one group slice.
    out = np.full_like(x, np.nan)
    if g_arr_1d_or_2d.ndim == 1:
        groups = g_arr_1d_or_2d
        uniq = np.unique(groups[np.isfinite(groups)] if groups.dtype.kind == 'f' else groups)
        for val in uniq:
            cols = groups == val
            if cols.sum() == 0:
                continue
            for t in range(x.shape[0]):
                row = x[t, cols]
                mask = np.isfinite(row)
                if mask.sum() == 0:
                    continue
                res = fn(row, mask)
                sl = np.zeros_like(row)
                sl[:] = np.nan
                sl[mask] = res[mask] if len(res) == len(row) else res
                out[t, cols] = sl
        return out
    # dynamic 2D: group ids vary per row
    for t in range(x.shape[0]):
        grow = g_arr_1d_or_2d[t]
        vals = np.unique(grow[np.isfinite(grow)])
        for val in vals:
            cols = grow == val
            row = x[t, cols]
            mask = np.isfinite(row)
            if mask.sum() == 0:
                continue
            res = fn(row, mask)
            sl = np.full_like(row, np.nan)
            sl[mask] = res[mask] if len(res) == len(row) else res
            out[t, cols] = sl
    return out


# Operator registry: name -> handler(name, node, env, args, ev). Handlers live in
# the operator-family modules and register themselves with @_register.
OPERATORS = {}


def _register(*names):
    def deco(fn):
        for n in names:
            if n in OPERATORS:
                raise RuntimeError(f'operator {n!r} registered twice')
            OPERATORS[n] = fn
        return fn
    return deco


def _eval_call(node, env):
    name, args = node.name, node.args
    ev = [eval_node(a, env) for a in args]
    handler = OPERATORS.get(name)
    if handler is None:
        raise WQError(f"Unknown operator '{name}'")
    return handler(name, node, env, args, ev)


def known_operators():
    """Sorted names of every operator the evaluator implements (the OPERATORS registry)."""
    return sorted(OPERATORS)


def _eval_call_scoped(node, env, scope):
    return _eval_with_scope(node, env, scope)


def _coerce_bin_operands(l, r, env):
    if getattr(env, 'verify_units', True):
        return l, r
    def _cv(v):
        if isinstance(v, (GroupVal, VectorVal)):
            return np.full_like(env.panel.fields['returns'], np.nan)
        return v
    return _cv(l), _cv(r)


def eval_node(node, env):
    if isinstance(node, Num):
        return node.v
    if isinstance(node, Field):
        return _field(node.name, env)
    if isinstance(node, Neg):
        x = eval_node(node.x, env)
        if isinstance(x, (GroupVal, VectorVal)):
            if not getattr(env, 'verify_units', True):
                return np.full_like(env.panel.fields['returns'], np.nan)
            raise WQError("Incompatible unit for input of '-', expected Unit[Matrix]")
        return -x
    if isinstance(node, Bin):
        l = eval_node(node.l, env)
        r = eval_node(node.r, env)
        l, r = _coerce_bin_operands(l, r, env)
        if node.op in ('+', '-', '*', '/', '^'):
            return _arith(node.op, l, r, node.op)
        if node.op in ('<', '>', '<=', '>=', '==', '!='):
            return _compare(node.op, l, r, node.op)
        if node.op in ('&', '|'):
            # Same NaN rule as and()/or() (audit P2): NaN in -> NaN out.
            res = (_boolify(l) & _boolify(r)) if node.op == '&' else (_boolify(l) | _boolify(r))
            out = np.asarray(res, dtype=np.float64)
            nanmask = None
            for v in (l, r):
                if isinstance(v, np.ndarray):
                    m_ = np.isnan(v)
                    nanmask = m_ if nanmask is None else (nanmask | m_)
            if nanmask is not None:
                out = np.where(nanmask, np.nan, out)
            elif any(isinstance(v, float) and v != v for v in (l, r)):
                return float('nan')
            return out if out.ndim else float(out)
        raise WQError(f"Unknown operator '{node.op}'")
    if isinstance(node, Call):
        try:
            return _eval_call(node, env)
        except WQError as e:
            if not getattr(env, 'verify_units', True) and 'Incompatible unit' in str(e):
                return np.full_like(env.panel.fields['returns'], np.nan)
            raise
    raise WQError(f"Cannot evaluate node {type(node).__name__}")
