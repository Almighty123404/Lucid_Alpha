"""Regression tests for the 2026-12-19 architecture audit fixes."""
import json
import os
from types import SimpleNamespace

from simulator import simulate


def test_error_run_writes_complete_artifact(panel, tmp_path):
    from reporting import build_run_artifact
    rep = simulate("rank(nonexistent_field)", panel)
    assert rep.get("error")
    run_dir, manifest = build_run_artifact(rep, "rank(nonexistent_field)", seed=11,
                                           mode="fast_gate", out_root=str(tmp_path))
    assert manifest["status"] == "ERROR"
    for name in ("report.html", "dashboard.html", "equity_curve.csv"):
        assert os.path.exists(os.path.join(run_dir, name))


def test_self_correlation_marked_unevaluated_without_refs(panel, refs):
    rep = simulate("rank(close)", panel)
    assert rep["unevaluated_gates"] == ["self_correlation"]
    assert rep["criteria"]["self_correlation"]["evaluated"] is False
    rep2 = simulate("rank(close)", panel, refs)
    assert rep2["unevaluated_gates"] == []
    assert rep2["criteria"]["self_correlation"]["evaluated"] is True


def _cli_args(tmp_path, **kw):
    base = dict(expr=None, expr_file=None, seed=11, dataset="synthetic", mode="fast_gate",
                include_private=False, verbose=False, no_refs=False,
                output=str(tmp_path / "runs"))
    base.update(kw)
    return SimpleNamespace(**base)


def test_cli_emits_result_json_and_handles_errors(monkeypatch, panel, tmp_path, capsys):
    import fastexp.cli as cli
    monkeypatch.setattr(cli, "_build_panel", lambda d, s: panel)
    cli.cmd_simulate(_cli_args(tmp_path, expr="rank(nonexistent_field)"))
    out = capsys.readouterr().out
    line = [ln for ln in out.splitlines() if ln.startswith(cli.RESULT_PREFIX)]
    assert len(line) == 1
    res = json.loads(line[0][len(cli.RESULT_PREFIX):])
    assert res["status"] == "ERROR"
    assert os.path.isdir(res["run_dir"])
    assert "DECISION : ERROR" in out


def test_cli_missing_expression_file_exits(tmp_path):
    import pytest
    import fastexp.cli as cli
    with pytest.raises(SystemExit):
        cli.cmd_simulate(_cli_args(tmp_path, expr_file=str(tmp_path / "missing.txt")))


def test_reference_pool_can_skip_trial_logging(panel, tmp_path, monkeypatch):
    import selection
    from simulator import build_reference_pool
    path = str(tmp_path / "trials.jsonl")
    monkeypatch.setattr(selection, "TRIALS_PATH", path)
    pool = build_reference_pool(panel, log_trials=False)
    assert pool
    assert not os.path.exists(path) or os.path.getsize(path) == 0
    assert selection.AUTO_LOG is True
