"""Element-wise arithmetic, logical and conditional operators."""
import numpy as np

from .evaluator import GroupVal, VectorVal, _arith, _arity, _boolify, _register
from .nodes import WQError


@_register('if_else')
def _op_if_else(name, node, env, args, ev):
    _arity(name, ev, 3)
    c, a, b = ev
    if isinstance(c, (GroupVal, VectorVal)) or isinstance(a, (GroupVal, VectorVal)) or isinstance(b, (GroupVal, VectorVal)):
        raise WQError(f"Incompatible unit for input of '{name}', expected Unit[Matrix]")
    cb = _boolify(c)
    with np.errstate(invalid='ignore'):
        out = np.where(cb, a, b)
    return np.asarray(out, dtype=np.float64)


@_register('abs', 'log', 'sign', 'sqrt')
def _op_abs(name, node, env, args, ev):
    _arity(name, ev, 1)
    x = ev[0]
    if isinstance(x, (GroupVal, VectorVal)):
        raise WQError(f"Incompatible unit for input of '{name}', expected Unit[Matrix]")
    with np.errstate(divide='ignore', invalid='ignore'):
        if name == 'abs':
            return np.abs(x)
        if name == 'log':
            return np.where(np.asarray(x) > 0, np.log(np.maximum(np.asarray(x, dtype=np.float64), 1e-300)), np.nan) if isinstance(x, np.ndarray) else float(np.log(x)) if x > 0 else float('nan')
        if name == 'sign':
            return np.sign(x)
        return np.sqrt(np.maximum(np.asarray(x, dtype=np.float64), 0.0)) if isinstance(x, np.ndarray) else float(np.sqrt(max(x, 0.0)))


@_register('max', 'min')
def _op_max(name, node, env, args, ev):
    _arity(name, ev, 2)
    a, b = ev
    if isinstance(a, (GroupVal, VectorVal)) or isinstance(b, (GroupVal, VectorVal)):
        raise WQError(f"Incompatible unit for input of '{name}', expected Unit[Matrix]")
    with np.errstate(invalid='ignore'):
        return np.maximum(a, b) if name == 'max' else np.minimum(a, b)


# ---- Batch 1: arithmetic aliases (strict: NaN propagates unless filter=true) ----
@_register('add', 'subtract', 'multiply', 'divide', 'power')
def _op_add(name, node, env, args, ev):
    _arity(name, ev, 2, 4)
    filt = bool(ev[2]) if len(ev) >= 3 and isinstance(ev[2], (int, float)) else False
    vals = list(ev[:2]) + ([ev[3]] if len(ev) == 4 else [])
    # filter=true: treat NaN as 0 before op; multi-arg fold for add/multiply/subtract
    ops = {'add': '+', 'subtract': '-', 'multiply': '*', 'divide': '/', 'power': '^'}
    op = ops[name]
    if filt:
        conv = [np.where(v != v, 0.0, v) if isinstance(v, np.ndarray) else (0.0 if isinstance(v, float) and v != v else v) for v in vals]
        r = conv[0]
        for b in conv[1:]:
            r = _arith(op, r, b, name)
        return r
    r = vals[0]
    for b in vals[1:]:
        r = _arith(op, r, b, name)
    return r


@_register('inverse')
def _op_inverse(name, node, env, args, ev):
    _arity(name, ev, 1)
    x = ev[0]
    if isinstance(x, (GroupVal, VectorVal)):
        raise WQError(f"Incompatible unit for input of '{name}', expected Unit[Matrix]")
    return _arith('/', 1.0, x, name)


@_register('reverse')
def _op_reverse(name, node, env, args, ev):
    _arity(name, ev, 1)
    x = ev[0]
    if isinstance(x, (GroupVal, VectorVal)):
        raise WQError(f"Incompatible unit for input of '{name}', expected Unit[Matrix]")
    return -x if isinstance(x, (int, float)) else np.negative(x)


@_register('signed_power')
def _op_signed_power(name, node, env, args, ev):
    _arity(name, ev, 2)
    a, b = ev
    if isinstance(a, (GroupVal, VectorVal)) or isinstance(b, (GroupVal, VectorVal)):
        raise WQError(f"Incompatible unit for input of '{name}', expected Unit[Matrix]")
    with np.errstate(divide='ignore', invalid='ignore'):
        s = np.sign(a)
        r = s * np.power(np.abs(a), b)
    if isinstance(r, np.ndarray):
        r = np.where(np.isinf(r), np.nan, r).astype(np.float64)
    elif isinstance(r, float) and not np.isfinite(r):
        r = float('nan')
    return r


# ---- Batch 1: logical ----
@_register('and', 'or')
def _op_and(name, node, env, args, ev):
    _arity(name, ev, 2)
    a, b = ev
    if isinstance(a, (GroupVal, VectorVal)) or isinstance(b, (GroupVal, VectorVal)):
        raise WQError(f"Incompatible unit for input of '{name}', expected Unit[Matrix]")
    ba, bb = np.asarray(_boolify(a)), np.asarray(_boolify(b))
    r = (ba & bb) if name == 'and' else (ba | bb)
    out = np.asarray(r, dtype=np.float64)
    # strict: NaN in either input -> NaN
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        out[np.isnan(a) | np.isnan(b)] = np.nan
    elif isinstance(a, np.ndarray):
        out[np.isnan(a)] = np.nan
    elif isinstance(b, np.ndarray):
        out[np.isnan(b)] = np.nan
    return out


@_register('not')
def _op_not(name, node, env, args, ev):
    _arity(name, ev, 1)
    x = ev[0]
    if isinstance(x, (GroupVal, VectorVal)):
        raise WQError(f"Incompatible unit for input of '{name}', expected Unit[Matrix]")
    if isinstance(x, np.ndarray):
        out = np.full_like(x, np.nan)
        m = np.isfinite(x)
        out[m] = np.where(_boolify(x[m]), 0.0, 1.0)
        return out
    if isinstance(x, float):
        return float('nan') if not np.isfinite(x) else (0.0 if x != 0 else 1.0)
    return 0.0 if not x else 1.0


@_register('is_nan')
def _op_is_nan(name, node, env, args, ev):
    _arity(name, ev, 1)
    x = ev[0]
    if isinstance(x, (GroupVal, VectorVal)):
        raise WQError(f"Incompatible unit for input of '{name}', expected Unit[Matrix]")
    if isinstance(x, np.ndarray):
        return np.isnan(x).astype(np.float64)
    if isinstance(x, float):
        return 1.0 if np.isnan(x) else 0.0
    return 0.0
