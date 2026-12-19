"""Rule-based research agents: idea skeletons, economic alignment, dimensional checks, component diagnostics and the Ideator/Optimizer teams.

Submodules:
    ideas        The Idea record and expression skeleton/shape helpers.
    alignment    Economic-alignment scoring and template family balance.
    dimensions   Dimensional (units) analysis of expressions.
    diagnostics  Per-component diagnostics and combination justification.
    teams        Template banks, the Ideator and Optimizer agents and make_teams().

Every name is re-exported here, so `from {this package} import X` works as before."""
import json
import numpy as np
import os
from lucid_alpha.engine.fastexpr import (parse, parse_program, to_expr, WQError, field_names, backfilled_fields, has_division,
                      bump_windows, add_backfill, swap_fields, wrap_ts_rank, wrap_decay,
                      wrap_group_neutralize, wrap_ts_delta, contains_group_neutralize,
                      wrap_trade_when, wrap_hump, wrap_truncate, wrap_regression_neut,
                      iter_nodes, Call, Bin, Neg, Field, Num, Assign, Env, eval_node, eval_program)
from lucid_alpha.engine.simulator import simulate, failed_criteria
from .ideas import (  # noqa: F401
    Idea,
    SIBLINGS,
    SPARSE_TOKENS,
    _skel,
    node_count,
    skeleton_of,
    window_tuple,
)
from .alignment import (  # noqa: F401
    ALIGN_KEYWORDS,
    FIELD_FAMILY_TOKENS,
    _leg_family,
    alignment_score,
    template_family_balance,
)
from .dimensions import (  # noqa: F401
    DIMENSIONS,
    _ADD_SUB,
    _LESS_OUT,
    _dim_of,
    dimension_check,
)
from .diagnostics import (  # noqa: F401
    _coverage_by_year,
    _curve_sentence,
    _signal_matrix,
    _split_top_components,
    combine_with_justification,
    compare_combined_vs_individual,
    diagnose_component,
)
from .teams import (  # noqa: F401
    Ideator,
    Optimizer,
    TEAM1_TEMPLATES,
    TEAM2_TEMPLATES,
    _mini,
    _score,
    make_teams,
)
