"""Dimensional (units) analysis of expressions."""
from lucid_alpha.engine.fastexpr import (parse, parse_program, to_expr, WQError, field_names, backfilled_fields, has_division,
                      bump_windows, add_backfill, swap_fields, wrap_ts_rank, wrap_decay,
                      wrap_group_neutralize, wrap_ts_delta, contains_group_neutralize,
                      wrap_trade_when, wrap_hump, wrap_truncate, wrap_regression_neut,
                      iter_nodes, Call, Bin, Neg, Field, Num, Assign, Env, eval_node, eval_program)


# Dimensional classes: CCY (money-like), COUNT (shares/volume), LESS
# (dimensionless: returns, scores, vols, ratios), GROUP (sector/industry maps),
# VECTOR (news-vector fields), BOOL (comparisons), DERIVED (products/ratios).
DIMENSIONS = {
    'open': 'CCY', 'high': 'CCY', 'low': 'CCY', 'close': 'CCY',
    'ebitda': 'CCY', 'sales': 'CCY', 'debt': 'CCY', 'assets': 'CCY',
    'cashflow_op': 'CCY',
    'liabilities_curr': 'CCY', 'assets_curr': 'CCY', 'cap': 'CCY', 'adv20': 'CCY',
    'volume': 'COUNT',
    'returns': 'LESS', 'buzz': 'LESS',
    'vwap': 'CCY', 'shares_out': 'COUNT', 'adv60': 'CCY',
    'cogs': 'CCY', 'gross_profit': 'CCY', 'operating_income': 'CCY',
    'net_income': 'CCY', 'eps': 'CCY', 'tax_expense': 'CCY', 'liabilities': 'CCY',
    'equity': 'CCY', 'cash_and_equiv': 'CCY', 'retained_earnings': 'CCY',
    'goodwill': 'CCY', 'working_capital': 'CCY', 'operating_cash_flow': 'CCY',
    'capex': 'CCY', 'free_cash_flow': 'CCY', 'dividends_paid': 'CCY',
    'return_assets': 'LESS',
    'operating_expense': 'CCY', 'ebit': 'CCY',
    'est_eps': 'CCY', 'est_revenue': 'CCY', 'est_eps_std': 'CCY',
    'recommendation': 'LESS', 'eps_surprise': 'LESS',
    'snt_news': 'LESS', 'snt_social': 'LESS', 'news_volume': 'COUNT',
    'iv_10': 'LESS', 'iv_30': 'LESS', 'hv_20': 'LESS', 'put_call_ratio': 'LESS',
    'opt_open_interest': 'COUNT', 'short_interest': 'COUNT',
    'days_to_cover': 'LESS', 'borrow_fee': 'LESS',
    'insider_buying': 'CCY', 'insider_selling': 'CCY',
    'revenue': 'CCY', 'op_income': 'CCY', 'ni': 'CCY', 'total_debt': 'CCY',
    'ocf': 'CCY', 'fcf': 'CCY', 'pcr': 'LESS',
    'implied_volatility_10': 'LESS', 'implied_volatility_30': 'LESS',
    'historical_volatility_20': 'LESS',
    'implied_volatility_call_10': 'LESS', 'implied_volatility_call_60': 'LESS',
    'implied_volatility_put_10': 'LESS', 'implied_volatility_put_60': 'LESS',
    'implied_volatility_call_720': 'LESS', 'implied_volatility_put_720': 'LESS',
    'nws12_afterhsz_01l': 'VECTOR', 'nan': 'LESS',
    'sector': 'GROUP', 'industry': 'GROUP', 'subindustry': 'GROUP',
    'country': 'GROUP', 'exchange': 'GROUP', 'market': 'GROUP',
    'nws12_afterhsz_01l': 'VECTOR', 'scl12_alltype_buzzvec': 'VECTOR', 'scl12_buzzvec': 'VECTOR', 'analyst_eps_estimates': 'VECTOR',
    'option_implied_vol_surface': 'VECTOR', 'segment_revenue': 'VECTOR',
    'price_volume_intraday': 'VECTOR',
}


_LESS_OUT = {'rank', 'quantile', 'zscore', 'normalize', 'winsorize', 'scale',
             'ts_zscore', 'ts_rank', 'ts_covariance', 'ts_corr', 'ts_regression',
             'group_rank', 'group_zscore', 'group_scale', 'bucket', 'densify',
             'ts_count_nans', 'ts_arg_max', 'ts_arg_min', 'days_from_last_change',
             'kth_element', 'last_diff_value', 'is_nan', 'not'}


_ADD_SUB = {'add', 'subtract'}


def _dim_of(node, scope=()):
    if isinstance(node, Num):
        return 'NUM'
    if isinstance(node, Field):
        if node.name in scope:
            return 'LESS'
        return DIMENSIONS.get(node.name, 'LESS')
    if isinstance(node, Neg):
        return _dim_of(node.x, scope)
    if isinstance(node, Bin):
        # Always validate children first: free operators (*, /, comparisons)
        # must not hide nested additive mismatches (e.g. rank(close+volume)).
        dl, dr = _dim_of(node.l, scope), _dim_of(node.r, scope)
        if node.op in ('+', '-'):
            if 'NUM' in (dl, dr):
                return dl if dr == 'NUM' else dr
            if dl != dr:
                raise WQError(f"dimension mismatch: {dl} {node.op} {dr}")
            return dl
        if node.op in ('<', '>', '<=', '>=', '==', '!=', '&', '|'):
            return 'BOOL'
        return 'DERIVED'
    if isinstance(node, Call):
        if node.name in _LESS_OUT:
            for a in node.args:  # still type-check args (catches rank(close+volume))
                _dim_of(a, scope)
            return 'LESS'
        if node.name in ('ts_mean', 'ts_std_dev', 'ts_sum', 'ts_product',
                         'ts_decay_linear', 'ts_delay', 'ts_backfill', 'ts_scale',
                         'ts_av_diff', 'ts_quantile', 'group_mean', 'group_backfill',
                         'abs', 'log', 'sign', 'sqrt', 'hump', 'truncate',
                         'inverse', 'reverse', 'signed_power', 'max', 'min',
                         'add', 'subtract', 'divide', 'multiply', 'power'):
            if node.name in _ADD_SUB or (node.name in ('max', 'min') and len(node.args) == 2):
                ds = [_dim_of(a, scope) for a in node.args[:2]]
                ds = [d for d in ds if d != 'NUM']
                if len(ds) == 2 and ds[0] != ds[1] and 'DERIVED' not in ds and 'BOOL' not in ds:
                    raise WQError(f"dimension mismatch in {node.name}: {ds[0]} vs {ds[1]}")
            if node.name in ('vec_avg', 'vec_mean', 'vec_sum', 'vec_max', 'vec_min', 'vec_std'):
                for a in node.args:
                    if _dim_of(a, scope) != 'VECTOR':
                        raise WQError(f"{node.name} expects a Vector field")
                return 'LESS'
            if node.name == 'group_neutralize' and len(node.args) >= 2:
                if _dim_of(node.args[1], scope) != 'GROUP':
                    raise WQError("group_neutralize expects a Group field")
            if node.name in ('trade_when', 'if_else'):
                if node.args and _dim_of(node.args[0], scope) not in ('BOOL', 'LESS', 'NUM'):
                    raise WQError(f"{node.name} condition must be boolean-like")
            inner = [_dim_of(a, scope) for a in node.args if not isinstance(a, Num)]
            inner = [d for d in inner if d not in ('GROUP', 'BOOL')]
            return inner[0] if inner else 'LESS'
        if node.name == 'group_neutralize' and len(node.args) >= 2:
            if _dim_of(node.args[1], scope) != 'GROUP':
                raise WQError("group_neutralize expects a Group field")
            return _dim_of(node.args[0], scope)
        if node.name in ('trade_when', 'if_else') and node.args:
            if _dim_of(node.args[0], scope) not in ('BOOL', 'LESS', 'NUM'):
                raise WQError(f"{node.name} condition must be boolean-like")
            if node.name == 'if_else' and len(node.args) == 3:
                branches = [_dim_of(node.args[1], scope), _dim_of(node.args[2], scope)]
                branches = [d for d in branches if d != 'NUM']
                if len(branches) == 2 and branches[0] != branches[1]:
                    raise WQError("if_else branches must have matching dimensions")
            return 'LESS'
        if node.name in ('vec_avg', 'vec_mean', 'vec_sum', 'vec_max', 'vec_min', 'vec_std'):
            for a in node.args:
                if _dim_of(a, scope) != 'VECTOR':
                    raise WQError(f"{node.name} expects a Vector field")
            return 'LESS'
        if node.name == 'vec_choose' and node.args:
            if _dim_of(node.args[0], scope) != 'VECTOR':
                raise WQError("vec_choose expects a Vector field as first arg")
            return 'LESS'
        for a in node.args:  # unknown ops: still validate args, result free
            _dim_of(a, scope)
        return 'DERIVED'
    if isinstance(node, Assign):
        return _dim_of(node.expr, scope)
    return 'LESS'


def dimension_check(expr_str):
    """Return list of dimensional violations ([] = clean, None = unchecked).

    Only additive (+/-) mismatches and group/vector misplacements are checked;
    products/ratios/comparisons are free (they produce derived/boolean dims).
    Lenient by design: unknown fields default to dimensionless.
    """
    try:
        bindings, final = parse_program(expr_str)
    except WQError:
        return None
    try:
        scope = []
        for binding in bindings:
            _dim_of(binding.expr, scope)
            scope.append(binding.name)
        _dim_of(final, scope)
    except WQError as e:
        return [str(e)]
    return []
