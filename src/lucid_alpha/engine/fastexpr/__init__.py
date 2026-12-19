"""FASTEXPR: the alpha expression language (tokenizer, parser, AST rewrites, operator registry and vectorised evaluator).

Submodules:
    nodes        AST node types and the language error type.
    parser       Tokenizer and recursive-descent parser for expressions and multi-statement programs.
    rewrite      AST utilities: serialisation, traversal, field queries and the structural rewrites used by optimizers.
    primitives   NumPy numerical kernels behind the operators: cross-sectional ranks/quantiles, rolling windows, group transforms.
    evaluator    Evaluation environment, value types, unit checks, the OPERATORS registry and eval_node / eval_program.
    ops_arithmetic Element-wise arithmetic, logical and conditional operators.
    ops_cross_sectional Cross-sectional operators: rank, quantile, zscore, normalize, winsorize, scale, bucket.
    ops_group    Group and neutralization operators.
    ops_vector   Vector-field reducers (vec_*).
    ops_timeseries Time-series operators (ts_* and friends).
    ops_transform Signal-shaping transforms: trade_when, hump, truncate.

Every name is re-exported here, so `from {this package} import X` works as before."""
import numpy as np
from .nodes import (  # noqa: F401
    Assign,
    Bin,
    Call,
    Field,
    Neg,
    Num,
    WQError,
)
from .parser import (  # noqa: F401
    Parser,
    SYMBOLS,
    _PREC,
    _split_top_level,
    parse,
    parse_any,
    parse_program,
    tokenize,
)
from .rewrite import (  # noqa: F401
    TS_WINDOW_ARG,
    _expr,
    add_backfill,
    backfilled_fields,
    bump_windows,
    contains_group_neutralize,
    field_names,
    has_division,
    iter_nodes,
    program_field_names,
    program_to_expr,
    swap_fields,
    to_expr,
    to_source,
    transform,
    wrap_decay,
    wrap_group_neutralize,
    wrap_hump,
    wrap_regression_neut,
    wrap_trade_when,
    wrap_truncate,
    wrap_ts_delta,
    wrap_ts_rank,
)
from .primitives import (  # noqa: F401
    _PPF_A,
    _PPF_B,
    _PPF_C,
    _PPF_D,
    _avg_rank0,
    _cs_mean_std,
    _cs_quantile_p,
    _cs_rank,
    _group_neutralize,
    _norm_ppf,
    _roll_arg_extreme,
    _roll_count_nans,
    _roll_mean,
    _roll_min_max,
    _roll_product,
    _roll_std,
    _roll_sum,
    _shift,
)
from .evaluator import (  # noqa: F401
    Env,
    GroupVal,
    OPERATORS,
    VectorVal,
    _arith,
    _arity,
    _boolify,
    _coerce_bin_operands,
    _compare,
    _cs,
    _eval_call,
    _eval_call_scoped,
    _eval_with_scope,
    _field,
    _group_apply,
    _need_group,
    _need_matrix,
    _need_window,
    _register,
    eval_node,
    eval_program,
    known_operators,
)
from . import ops_arithmetic  # noqa: F401  (imported for its side effects)
from . import ops_cross_sectional  # noqa: F401  (imported for its side effects)
from . import ops_group  # noqa: F401  (imported for its side effects)
from . import ops_vector  # noqa: F401  (imported for its side effects)
from . import ops_timeseries  # noqa: F401  (imported for its side effects)
from . import ops_transform  # noqa: F401  (imported for its side effects)
