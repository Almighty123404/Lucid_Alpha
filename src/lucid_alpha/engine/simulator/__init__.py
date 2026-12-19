"""Backtest simulator: universe and eligibility masks, signal-to-weights portfolio construction, PnL/turnover metrics, BRAIN-style checks and the simulate() entry point.

Submodules:
    universe     Settings coercion, signal evaluation and the universe/eligibility masks.
    portfolio    Portfolio construction: neutralization, decay, signal-to-weights and delay.
    metrics      PnL, Sharpe, turnover, fitness, period/yearly splits and self-correlation.
    fidelity     High-fidelity cost/capacity report and the capacity frontier.
    checks       Diagnostic BRAIN-style checks (not gates).
    core         simulate(): runs one alpha end to end, applies the frozen gates and logs the trial.
    references   Reference-alpha pool for the self-correlation gate.

Every name is re-exported here, so `from {this package} import X` works as before."""
import copy
import json
import warnings
import numpy as np
from lucid_alpha.engine.fastexpr import parse, parse_program, eval_node, eval_program, Env, WQError
from lucid_alpha.core.config import (SimulationSettings, ExecutionSettings, DEFAULT_SETTINGS, DEFAULT_EXECUTION, CUTOFFS as _CFG_CUTOFFS,
                    get_cutoff, subuniverse_cutoff, UNIVERSES)
from .universe import (  # noqa: F401
    CUTOFFS,
    MIN_NAMES,
    _coerce_settings,
    _eligibility_mask,
    _shift_rows,
    _signal_from_expr,
    _universe_mask,
)
from .portfolio import (  # noqa: F401
    _apply_decay,
    _apply_delay,
    _apply_neutralization,
    _weights_from_signal,
)
from .metrics import (  # noqa: F401
    _fitness,
    _live_start,
    _metrics_from_weights,
    _period_metrics,
    _period_splits,
    _pnl_series,
    _reporting_series,
    _roll_std_plain,
    _rolling_self_corr,
    _safe_corr,
    _sharpe,
    _turnover_series,
    _yearly,
)
from .fidelity import (  # noqa: F401
    _high_fidelity_report,
    capacity_frontier,
)
from .checks import (  # noqa: F401
    _brain_checks,
)
from .core import (  # noqa: F401
    _log_trial,
    failed_criteria,
    save_json,
    save_report,
    simulate,
)
from .references import (  # noqa: F401
    DEFAULT_REF_EXPRS,
    _build_reference_pool,
    build_reference_pool,
)
