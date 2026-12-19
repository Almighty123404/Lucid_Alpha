"""Run artifacts: manifests and run ids, series and CSV exports, the HTML report and dashboard, and run comparison.

Submodules:
    manifest     Run identity: engine version, expression hash, git state, environment, run ids and the manifest schema.
    series       Equity, drawdown, rolling Sharpe and exposure series derived from a simulation.
    csv_export   CSV writers for metrics, yearly/period tables, equity, drawdown and exposures.
    report_html  The static five-screen HTML report.
    dashboard    The interactive HTML dashboard.
    artifact     build_run_artifact() (writes reports/runs/<run_id>/), load_summary() and compare_runs().

Every name is re-exported here, so `from {this package} import X` works as before."""
import hashlib
import json
import os
import subprocess
import numpy as np
from lucid_alpha.core.config import GATE_VERSION as _GATE_VERSION, CONFIG_VERSION as _CONFIG_VERSION  # noqa: E402
from lucid_alpha.core.paths import PROJECT_ROOT as _PROJECT_ROOT  # noqa: E402
from .manifest import (  # noqa: F401
    ENGINE_VERSION,
    _REPO_DIR,
    _environment,
    _iso_now,
    _labels,
    _manifest,
    _status,
    git_dirty,
    git_sha,
    hash_expr,
    make_run_id,
    run_key,
    validate_manifest,
)
from .series import (  # noqa: F401
    _cum,
    _drawdown_pct,
    _rolling_sharpe,
    build_series_arrays,
    exposures_from_weights,
)
from .csv_export import (  # noqa: F401
    _csv_cell,
    _write_csv,
    write_drawdown_csv,
    write_equity_csv,
    write_exposures_csv,
    write_metrics_csv,
    write_periods_csv,
    write_yearly_csv,
)
from .report_html import (  # noqa: F401
    _criteria_table,
    _screen1,
    _screen2,
    _screen3,
    _screen4,
    _screen5,
    _svg_line,
    render_report,
)
from .dashboard import (  # noqa: F401
    _DASH_FOOT,
    _DASH_HEAD,
    _charts,
    _js_arr,
    _json_default,
    _monthly_heatmap,
    _wrap_chart,
    render_dashboard,
)
from .artifact import (  # noqa: F401
    build_run_artifact,
    compare_runs,
    load_summary,
)
