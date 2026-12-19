"""Regression tests for the 2026-12-19 architecture audit fixes."""
import json
import os
from types import SimpleNamespace

from lucid_alpha.engine.simulator import simulate


def test_error_run_writes_complete_artifact(panel, tmp_path):
    from lucid_alpha.reporting import build_run_artifact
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
    from lucid_alpha.stats import selection
    from lucid_alpha.engine.simulator import build_reference_pool
    path = str(tmp_path / "trials.jsonl")
    monkeypatch.setattr(selection, "TRIALS_PATH", path)
    pool = build_reference_pool(panel, log_trials=False)
    assert pool
    assert not os.path.exists(path) or os.path.getsize(path) == 0
    assert selection.AUTO_LOG is True


def test_engine_operator_registry_covers_dispatch():
    from lucid_alpha.engine.fastexpr import known_operators
    ops = known_operators()
    for name in ("rank", "abs", "log", "winsorize", "ts_mean", "vec_avg", "trade_when"):
        assert name in ops


def test_server_registry_comes_from_engine():
    from fastexp.server import _engine_registry
    from lucid_alpha.engine.fastexpr import known_operators
    reg = _engine_registry()
    assert [o["name"] for o in reg["operators"]] == known_operators()
    assert "close" in reg["fields"] and "industry" in reg["fields"]
    for ghost in ("market_cap", "opex", "group"):
        assert ghost not in reg["fields"]


def test_server_result_parsing_and_status():
    from fastexp.server import _parse_result_line, _job_status
    assert _parse_result_line('RESULT_JSON {"run_id": "r1", "status": "PASS"}')["run_id"] == "r1"
    assert _parse_result_line("RUN      : r1") is None
    assert _parse_result_line("RESULT_JSON {bad") is None
    assert _job_status(["PASS", "PASS"]) == "PASS"
    assert _job_status(["PASS", "FAIL"]) == "FAIL"
    assert _job_status(["PASS", "ERROR"]) == "ERROR"
    assert _job_status([]) == "ERROR"


def test_server_runs_real_cli_and_attributes_runs(monkeypatch, tmp_path):
    """Two overlapping fake CLI processes each get only their own run ids."""
    import asyncio
    import sys
    import fastexp.server as srv

    script = tmp_path / "fake_cli.py"
    script.write_text(
        "import sys, time, json\n"
        "rid = sys.argv[-1]\n"
        "time.sleep(0.2)\n"
        "print('RESULT_JSON ' + json.dumps({'run_id': rid, 'status': 'FAIL'}), flush=True)\n")

    real_exec = asyncio.create_subprocess_exec

    async def fake_exec(*cmd, **kw):
        # cmd ends with the job's own args; the last one is the run id to report
        return await real_exec(sys.executable, str(script), cmd[-1],
                               stdout=kw["stdout"], stderr=kw["stderr"])

    monkeypatch.setattr(srv.asyncio, "create_subprocess_exec", fake_exec)

    async def go():
        jobs = [srv.JOBS.create("simulate", [rid]) for rid in ("run_a", "run_b")]
        await asyncio.gather(*(srv._run_cli_now(j, j["args"]) for j in jobs))
        return jobs

    a, b = asyncio.run(go())
    assert a["run_ids"] == ["run_a"] and b["run_ids"] == ["run_b"]
    assert a["status"] == b["status"] == "FAIL"


def test_real_data_cache_round_trip(monkeypatch, tmp_path):
    """Second call must hit the cache (no download) and give the same panel."""
    import numpy as np
    from lucid_alpha.data import real_data as rd

    calls = []

    def fake_download(tickers, start, end):
        calls.append(list(tickers))
        T, N = 300, len(tickers)
        rng = np.random.default_rng(0)
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (T, N)), 0))
        c[:, 0] = np.nan  # one ticker fails the coverage filter
        d = np.arange("2020-01-01", "2021-12-31", dtype="datetime64[D]")[:T]
        return d, {"open": c, "high": c * 1.01, "low": c * 0.99, "close": c,
                   "volume": np.full((T, N), 1e6)}, list(tickers)

    monkeypatch.setattr(rd, "_download_ohlcv", fake_download)
    path = str(tmp_path / "cache.npz")
    p1 = rd.generate_real_panel(n_stocks=200, cache_path=path)
    p2 = rd.generate_real_panel(n_stocks=200, cache_path=path)
    assert len(calls) == 1
    assert len(calls[0]) == len(set(calls[0]))  # duplicates removed
    assert p1.dataset_id == p2.dataset_id


def test_manifest_records_full_settings(panel, tmp_path):
    from lucid_alpha.reporting import build_run_artifact, validate_manifest
    from lucid_alpha.core.config import GATE_VERSION
    reps = [simulate("rank(close)", panel, settings={"decay": d}) for d in (0, 10)]
    mans = [build_run_artifact(r, "rank(close)", seed=11, mode="fast_gate",
                               out_root=str(tmp_path / str(i)))[1]
            for i, r in enumerate(reps)]
    for m in mans:
        validate_manifest(m)
        assert m["gate_version"] == GATE_VERSION
        assert m["environment"]["packages"]["numpy"]
        assert set(m["simulation_settings"]) >= {"delay", "decay", "region", "nanHandling"}
    assert mans[0]["simulation_settings"]["decay"] == 0
    assert mans[1]["simulation_settings"]["decay"] == 10


def test_trial_log_failure_is_reported_and_hash_only(panel, tmp_path, monkeypatch):
    from lucid_alpha.stats import selection
    bad = tmp_path / "is_a_dir"
    bad.mkdir()
    monkeypatch.setattr(selection, "TRIALS_PATH", str(bad))
    rep = simulate("rank(close)", panel)
    assert rep["trial_logged"] is False and rep.get("trial_log_error")

    good = tmp_path / "trials.jsonl"
    monkeypatch.setattr(selection, "TRIALS_PATH", str(good))
    rep = simulate("rank(close)", panel)
    assert rep["trial_logged"] is True
    row = json.loads(good.read_text().splitlines()[-1])
    assert row["skeleton"].startswith("sha256:") and "close" not in row["skeleton"]


def test_batch_labels_per_line_settings_resume_and_report(monkeypatch, panel, tmp_path, capsys):
    import fastexp.cli as cli
    monkeypatch.setattr(cli, "_build_panel", lambda d, s: panel)
    src = tmp_path / "b.jsonl"
    src.write_text("\n".join(json.dumps(r) for r in [
        {"name": "mom", "family": "momentum", "hypothesis": "h", "expr": "rank(ts_zscore(close, 60))", "decay": 2},
        # different window: identical expressions in the same second still share a
        # run_id until the run-id uniqueness fix (other branch) lands
        {"name": "mom_sub", "family": "momentum", "expr": "rank(ts_zscore(close, 120))",
         "settings": {"neutralization": "SUBINDUSTRY"}},
        {"name": "bad_settings", "expr": "rank(close)", "delay": 7},
        "not an object",
    ]) + "\n")
    out = tmp_path / "runs"
    args = dict(input=str(src), seed=11, dataset="synthetic", mode="fast_gate",
                include_private=False, verbose=False, no_refs=True, output=str(out),
                universe=None, neutralization=None, truncation=None, decay=None, resume=False)
    cli.cmd_batch(SimpleNamespace(**args))
    mans = {}
    for d in os.listdir(out):
        m = json.load(open(out / d / "manifest.json"))
        mans[m["labels"]["name"]] = m
    assert set(mans) == {"mom", "mom_sub", "bad_settings"}
    assert mans["mom"]["simulation_settings"]["decay"] == 2
    assert mans["mom_sub"]["simulation_settings"]["neutralization"] == "SUBINDUSTRY"
    assert mans["bad_settings"]["status"] == "ERROR"
    assert "hypothesis" not in mans["mom"]["labels"]  # hypothesis is private by default
    assert len({m["run_key"] for m in mans.values()}) == 3

    capsys.readouterr()
    cli.cmd_batch(SimpleNamespace(**{**args, "resume": True}))
    assert "0 runs written" in capsys.readouterr().out
    assert len(os.listdir(out)) == 3

    cli.cmd_report(SimpleNamespace(output=str(out), status=None, family="momentum", csv=None))
    rep_out = capsys.readouterr().out
    assert "mom_sub" in rep_out and "bad_settings" not in rep_out and "2 runs" in rep_out


def test_server_jsonl_upload_keeps_records():
    from fastexp.server import _parse_batch_records
    recs = _parse_batch_records('{"expr": "x", "decay": 3, "name": "n"}\nbad\n[1]\n', "f.jsonl")
    assert recs == [{"expr": "x", "decay": 3, "name": "n"}]
    assert _parse_batch_records("a\nb\n", "f.txt") == [{"expression": "a"}, {"expression": "b"}]


def test_drawdown_series_uses_invested_capital():
    """drawdown.csv matches metrics.drawdown_pct units (% of book/2), never -200%."""
    import numpy as np
    from lucid_alpha.reporting import _drawdown_pct
    cum = np.array([0.01, 0.005, 0.02, 0.0])
    dd = _drawdown_pct(cum, invested=0.5)
    assert np.allclose(dd, [0.0, -1.0, 0.0, -4.0])
    # a first-day loss counts against a zero peak
    assert _drawdown_pct(np.array([-0.01]), invested=0.5)[0] == -2.0
    assert _drawdown_pct(np.array([])).size == 0
