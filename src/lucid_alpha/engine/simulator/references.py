"""Reference-alpha pool for the self-correlation gate."""
from lucid_alpha.engine.fastexpr import parse, parse_program, eval_node, eval_program, Env, WQError

from .core import simulate


# Default reference pool for the self-correlation gate. Shared by run.py, the
# CLI, the SDK and the Studio so every entry point evaluates the same gate.
DEFAULT_REF_EXPRS = [
    ("ref_mom60", "ts_mean(returns, 60)"),
    ("ref_rev5", "-ts_zscore(returns, 5)"),
    ("ref_quality", "rank(ts_backfill(ebitda, 63) / ts_backfill(assets, 63))"),
    ("ref_volume_spike", "rank(volume / ts_mean(volume, 20))"),
    ("ref_mom120", "ts_zscore(close, 120)"),
    ("ref_lowvol", "-rank(ts_std_dev(returns, 20))"),
    ("ref_asset_turnover", "rank(ts_backfill(sales, 63) / ts_backfill(assets, 63))"),
    ("ref_highvol", "rank(ts_std_dev(returns, 20))"),
]


def build_reference_pool(panel, named_exprs=None, settings=None, log_trials=True):
    """Simulate the reference alphas once and return their PnL pool.

    log_trials=True keeps the historical behaviour (run.py / competition).
    User-facing entry points pass False so that loading the fixed reference
    pool for every single run does not add 8 trials to N_trials each time.
    """
    if named_exprs is None:
        named_exprs = DEFAULT_REF_EXPRS
    if log_trials:
        return _build_reference_pool(panel, named_exprs, settings)
    from lucid_alpha.stats import selection as _sel
    prev, _sel.AUTO_LOG = _sel.AUTO_LOG, False
    try:
        return _build_reference_pool(panel, named_exprs, settings)
    finally:
        _sel.AUTO_LOG = prev


def _build_reference_pool(panel, named_exprs, settings=None):
    pool = []
    for name, expr in named_exprs:
        try:
            rep = simulate(expr, panel, (), (), settings=settings)
            if rep.get('error'):
                continue
            pool.append({'name': name, 'expr': expr, 'pnl': rep['pnl'],
                         'sharpe': rep['metrics']['sharpe']})
        except WQError:
            continue
    return pool
