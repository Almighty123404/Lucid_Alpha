"""Operator / field / template registry shared by the Web Studio and the agent layer.

Pure data (no FastAPI import) so the agent tools and the MCP server can serve the
same operator docs the editor autocompletes from.
"""

# Every operator fastexpr evaluates, documented. tests/test_lab_api.py checks
# this list against fastexpr.known_operators() so a new engine operator without
# docs fails CI.
def _op(name, sig, category, doc):
    return {"name": name, "sig": sig, "category": category, "doc": doc}


OPERATORS = [
    # Arithmetic and logic
    _op("abs", "abs(x)", "Arithmetic", "Absolute value."),
    _op("log", "log(x)", "Arithmetic", "Natural logarithm; non-positive inputs give NaN."),
    _op("sign", "sign(x)", "Arithmetic", "Sign of x: -1, 0 or 1."),
    _op("sqrt", "sqrt(x)", "Arithmetic", "Square root; negative inputs give NaN."),
    _op("max", "max(x, y)", "Arithmetic", "Element-wise maximum of two inputs."),
    _op("min", "min(x, y)", "Arithmetic", "Element-wise minimum of two inputs."),
    _op("add", "add(x, y, filter=false)", "Arithmetic", "x + y. With filter=true, NaN is treated as 0."),
    _op("subtract", "subtract(x, y, filter=false)", "Arithmetic", "x - y. With filter=true, NaN is treated as 0."),
    _op("multiply", "multiply(x, y, filter=false)", "Arithmetic", "x * y. With filter=true, NaN is treated as 0."),
    _op("divide", "divide(x, y)", "Arithmetic", "x / y with unit checking."),
    _op("power", "power(x, y)", "Arithmetic", "x raised to y."),
    _op("inverse", "inverse(x)", "Arithmetic", "1 / x."),
    _op("reverse", "reverse(x)", "Arithmetic", "-x."),
    _op("signed_power", "signed_power(x, a)", "Arithmetic", "sign(x) * |x|^a."),
    _op("if_else", "if_else(cond, a, b)", "Logic", "a where cond is true, otherwise b."),
    _op("and", "and(a, b)", "Logic", "Logical AND of two conditions."),
    _op("or", "or(a, b)", "Logic", "Logical OR of two conditions."),
    _op("not", "not(x)", "Logic", "Logical negation; NaN stays NaN."),
    _op("is_nan", "is_nan(x)", "Logic", "1 where x is NaN, otherwise 0."),
    _op("nan", "nan", "Logic", "The NaN constant, e.g. as the else-branch of if_else."),
    # Cross-sectional
    _op("rank", "rank(x)", "Cross-sectional", "Cross-sectional rank scaled to [0, 1]."),
    _op("zscore", "zscore(x)", "Cross-sectional", "Cross-sectional z-score (mean 0, std 1)."),
    _op("scale", "scale(x, scale=1, longscale=1, shortscale=1)", "Cross-sectional", "Scale so the sum of absolute weights equals the target."),
    _op("quantile", "quantile(x, driver=1)", "Cross-sectional", "Gaussianised rank; driver 0 uniform, 1 gaussian, 2 cauchy."),
    _op("normalize", "normalize(x, useStd=false, limit=0)", "Cross-sectional", "Demean each day; divide by std if useStd; clamp to ±limit."),
    _op("winsorize", "winsorize(x, std=4)", "Cross-sectional", "Clamp to mean ± std × sd each day."),
    _op("bucket", "bucket(x, nbuckets=10) | bucket(x, low, high, step)", "Cross-sectional", "Bucket ids per row, usable as a group."),
    _op("densify", "densify(g)", "Cross-sectional", "Renumber group ids to a dense 0..k-1 range."),
    _op("regression_neut", "regression_neut(x, f1, …, f5)", "Cross-sectional", "Daily cross-sectional residual of x after regressing on up to five factors plus intercept."),
    # Group
    _op("group_neutralize", "group_neutralize(x, g)", "Group", "Demean x within group g (industry, sector, subindustry, market)."),
    _op("group_rank", "group_rank(x, g)", "Group", "Rank within group g."),
    _op("group_zscore", "group_zscore(x, g)", "Group", "Z-score within group g."),
    _op("group_scale", "group_scale(x, g)", "Group", "Scale within group g so sum |x| = 1."),
    _op("group_mean", "group_mean(x, g, w)", "Group", "Group mean, optionally weighted."),
    _op("group_backfill", "group_backfill(x, g, d, std=4)", "Group", "Fill NaN with the winsorised (mean ± std × sd) mean of the same group's values over the last d days."),
    # Vector
    _op("vec_avg", "vec_avg(x)", "Vector", "Average across a vector field's elements."),
    _op("vec_mean", "vec_mean(x)", "Vector", "Alias of vec_avg."),
    _op("vec_sum", "vec_sum(x)", "Vector", "Sum across a vector field's elements."),
    _op("vec_max", "vec_max(x)", "Vector", "Maximum across a vector field's elements."),
    _op("vec_min", "vec_min(x)", "Vector", "Minimum across a vector field's elements."),
    _op("vec_std", "vec_std(x)", "Vector", "Standard deviation across a vector field's elements."),
    _op("vec_choose", "vec_choose(x, k)", "Vector", "Pick element k of a vector field (strike, tenor or quarter)."),
    _op("vector_neut", "vector_neut(x, f)", "Vector", "Remove x's projection on factor f each day."),
    _op("group_vector_neut", "group_vector_neut(x, f, g)", "Vector", "vector_neut applied within each group-day."),
    # Time-series
    _op("ts_mean", "ts_mean(x, d)", "Time-series", "Trailing mean over d days."),
    _op("ts_std_dev", "ts_std_dev(x, d)", "Time-series", "Trailing standard deviation over d days."),
    _op("ts_zscore", "ts_zscore(x, d)", "Time-series", "Trailing z-score over d days."),
    _op("ts_decay_linear", "ts_decay_linear(x, d)", "Time-series", "Linearly decaying weighted mean over d days."),
    _op("ts_delta", "ts_delta(x, d)", "Time-series", "x minus its value d days ago."),
    _op("ts_delay", "ts_delay(x, d)", "Time-series", "Value d days earlier."),
    _op("ts_backfill", "ts_backfill(x, d)", "Time-series", "Carry the latest finite value forward up to d days."),
    _op("ts_rank", "ts_rank(x, d)", "Time-series", "Rank of today's value within the trailing d days, on [0, 1]; ties count half."),
    _op("ts_sum", "ts_sum(x, d)", "Time-series", "Trailing sum over d days."),
    _op("ts_product", "ts_product(x, d)", "Time-series", "Trailing product over d days."),
    _op("ts_count_nans", "ts_count_nans(x, d)", "Time-series", "Number of NaN values in the trailing d days."),
    _op("ts_av_diff", "ts_av_diff(x, d)", "Time-series", "x minus its trailing d-day mean."),
    _op("ts_scale", "ts_scale(x, d, constant=0)", "Time-series", "(x - trailing min) / (trailing max - trailing min) + constant."),
    _op("ts_arg_max", "ts_arg_max(x, d)", "Time-series", "Days since the trailing maximum."),
    _op("ts_arg_min", "ts_arg_min(x, d)", "Time-series", "Days since the trailing minimum."),
    _op("ts_corr", "ts_corr(x, y, d)", "Time-series", "Trailing correlation of x and y."),
    _op("ts_covariance", "ts_covariance(x, y, d)", "Time-series", "Trailing covariance of x and y."),
    _op("ts_regression", "ts_regression(y, x, d, lag=0, rettype=0)", "Time-series", "Trailing regression of y on x; rettype 0 slope, 1 intercept, 2 residual."),
    _op("ts_quantile", "ts_quantile(x, d)", "Time-series", "Gaussianised trailing rank."),
    _op("ts_step", "ts_step(1)", "Time-series", "Day counter broadcast to the panel."),
    _op("kth_element", "kth_element(x, d, k)", "Time-series", "k-th most recent valid value within d days."),
    _op("last_diff_value", "last_diff_value(x, d)", "Time-series", "Most recent value within d days that differs from today's."),
    _op("days_from_last_change", "days_from_last_change(x)", "Time-series", "Days since x last changed."),
    # Trading
    _op("trade_when", "trade_when(trigger, x, exit)", "Trading", "Take x when trigger is true, otherwise keep the previous value; close when exit > 0 (exit=-1 disables)."),
    _op("hump", "hump(x, h=0.01)", "Trading", "Keep yesterday's value unless the change exceeds h as a fraction of today's gross signal."),
    _op("truncate", "truncate(x, m=0.05)", "Trading", "Clip the signal to [-m, m] element-wise."),
]

CATEGORY_ORDER = ["Arithmetic", "Logic", "Cross-sectional", "Group", "Vector", "Time-series", "Trading"]


FIELDS = [
    "close", "open", "high", "low", "volume", "vwap", "returns", "adv20",
    "cap", "market_cap", "ebitda", "ebit", "assets", "liabilities", "debt",
    "sales", "opex", "equity", "rnd", "cashflow_op", "margin", "leverage",
    "sector", "industry", "subindustry", "group",
]

TEMPLATES = [
    {"name": "Momentum", "expr": "rank(ts_zscore(close, 120))",
     "desc": "Ranked trailing price momentum."},
    {"name": "Mean Reversion", "expr": "-ts_zscore(returns, 5)",
     "desc": "Short 5-day winners (reversal)."},
    {"name": "Volume Shock", "expr": "rank(volume / ts_mean(volume, 20))",
     "desc": "Volume relative to its 20-day mean."},
    {"name": "Quality", "expr": "rank(ts_backfill(ebitda, 63) / ts_backfill(assets, 63))",
     "desc": "EBITDA/assets, point-in-time backfilled."},
    {"name": "Low Volatility", "expr": "-rank(ts_std_dev(returns, 20))",
     "desc": "Short high-volatility names."},
    {"name": "Asset Turnover", "expr": "rank(ts_backfill(sales, 63) / ts_backfill(assets, 63))",
     "desc": "Sales/assets efficiency."},
    {"name": "High Volatility", "expr": "rank(ts_std_dev(returns, 20))",
     "desc": "Long high-volatility names (unusual-vol)."},
    {"name": "Slow Momentum", "expr": "ts_mean(returns, 60)",
     "desc": "Trailing 60-day mean return."},
]
