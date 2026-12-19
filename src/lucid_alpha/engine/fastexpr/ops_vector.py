"""Vector-field reducers (vec_*)."""
import numpy as np

from .evaluator import VectorVal, _arity, _register
from .nodes import WQError


@_register('vec_avg', 'vec_mean', 'vec_sum', 'vec_max', 'vec_min', 'vec_std')
def _op_vec_avg(name, node, env, args, ev):
    _arity(name, ev, 1)
    v = ev[0]
    if not isinstance(v, VectorVal):
        raise WQError(f"Incompatible unit for input of '{name}', expected Unit[Vector]")
    stack = np.stack(v.parts)
    valid = np.isfinite(stack)
    any_valid = valid.any(0)
    if name == 'vec_sum':
        s = np.where(valid, stack, 0.0).sum(0)
        return np.where(any_valid, s, np.nan)
    if name == 'vec_max':
        s = np.where(valid, stack, -np.inf).max(0)
        return np.where(any_valid, s, np.nan)
    if name == 'vec_min':
        s = np.where(valid, stack, np.inf).min(0)
        return np.where(any_valid, s, np.nan)
    if name == 'vec_std':
        cnt = valid.sum(0)
        mu = np.where(valid, stack, 0.0).sum(0) / np.maximum(cnt, 1)
        var = np.where(valid, (stack - mu) ** 2, 0.0).sum(0) / np.maximum(cnt - 1, 1)
        return np.where(cnt >= 2, np.sqrt(np.maximum(var, 0.0)), np.nan)
    cnt = valid.sum(0)
    s = np.where(valid, stack, 0.0).sum(0)
    return np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)


@_register('vec_choose')
def _op_vec_choose(name, node, env, args, ev):
    # vec_choose(vector_field, index): pick one element of the 3D tensor
    # (Brain idiom for strikes/tenors/quarters). Index is a literal.
    _arity(name, ev, 2)
    v = ev[0]
    if not isinstance(v, VectorVal):
        raise WQError(f"Incompatible unit for input of '{name}', expected Unit[Vector]")
    k = ev[1]
    if isinstance(k, np.ndarray) or not isinstance(k, (int, np.integer)):
        raise WQError(f"Incompatible unit for input of '{name}', expected scalar index")
    if not v.parts:
        raise WQError("vec_choose cannot select from an empty vector")
    k = int(k)
    if not 0 <= k < len(v.parts):
        raise WQError(f"vec_choose index {k} out of bounds [0, {len(v.parts) - 1}]")
    return np.asarray(v.parts[k], dtype=np.float64)
