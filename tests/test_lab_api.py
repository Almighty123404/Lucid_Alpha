"""Lab website API (fastexp/lab_api.py) + operator catalog.

Fast: builds one small run artifact from the session panel and points the
router at temp directories, so no subprocess or full-size simulation runs.
"""
import json
from pathlib import Path

import pytest

import fastexp.lab_api as lab
from fastexp.registry import OPERATORS, CATEGORY_ORDER
from fastexp.server import app

pytestmark = pytest.mark.filterwarnings(
    "ignore:Using `httpx` with `starlette.testclient` is deprecated")

ROOT = Path(__file__).resolve().parent.parent


def test_every_engine_operator_is_documented():
    from lucid_alpha.engine.fastexpr import known_operators
    documented = {o["name"] for o in OPERATORS}
    missing = set(known_operators()) - documented
    assert not missing, f"add docs to fastexp/registry.py for: {sorted(missing)}"
    assert len(documented) == len(OPERATORS), "duplicate registry entries"
    assert {o["category"] for o in OPERATORS} <= set(CATEGORY_ORDER)


@pytest.fixture(scope="module")
def lab_dirs(panel, tmp_path_factory):
    from lucid_alpha.engine.simulator import simulate
    from lucid_alpha.reporting import build_run_artifact
    root = tmp_path_factory.mktemp("lab")
    runs = root / "reports" / "runs"
    rep = simulate("-ts_zscore(returns, 21)", panel, (), ())
    d, man = build_run_artifact(rep, "-ts_zscore(returns, 21)", seed=11, mode="fast_gate",
                                out_root=str(runs))
    reports = root / "reports"
    (reports / "round_1.json").write_text(json.dumps({
        "round": 1, "winner": None,
        "teams": [{"team": "T", "final_expression": "rank(close)", "passed": False,
                   "report": {"metrics": {"sharpe": float("nan")}, "_report": "x"},
                   "stability": None, "complexity": 2,
                   "promotion": {"eligible": False, "info": {"reasons": ["r"]}},
                   "rescue_pool": [{"round": 1, "pnl": [1, 2]}]}]}))
    (reports / "trials.jsonl").write_text(
        json.dumps({"skeleton": "a", "dataset_id": "d" * 20, "passed": True, "scope": "competition"}) + "\n"
        + json.dumps({"skeleton": "b", "dataset_id": "d" * 20, "passed": False}) + "\n")
    return {"root": root, "runs": runs, "reports": reports, "run_id": man["run_id"]}


@pytest.fixture()
def client(lab_dirs, monkeypatch):
    from fastapi.testclient import TestClient
    monkeypatch.setattr(lab, "RUNS_DIR", lab_dirs["runs"])
    monkeypatch.setattr(lab, "REPORTS_DIR", lab_dirs["reports"])
    with TestClient(app) as c:
        yield c


def test_run_detail_series_and_audit(client, lab_dirs):
    rid = lab_dirs["run_id"]
    d = client.get(f"/api/v1/lab/runs/{rid}").json()
    assert d["manifest"]["run_id"] == rid
    assert set(d["gates"]) >= {"sharpe", "fitness", "turnover"}
    assert d["provenance"]["expression"] is None  # redacted by default
    assert d["audit"]["verdict"] == "PASS" and not d["audit"]["leak"]
    s = client.get(f"/api/v1/lab/runs/{rid}/series").json()
    assert len(s["equity"]["date"]) == len(s["equity"]["raw_equity"]) > 0
    assert client.get("/api/v1/lab/runs/..%2F..%2Fetc").status_code == 404
    assert client.get("/api/v1/lab/runs/nope").status_code == 404


def test_compare_same_run(client, lab_dirs):
    rid = lab_dirs["run_id"]
    c = client.get(f"/api/v1/lab/compare?a={rid}&b={rid}").json()
    assert c["rows"] and all(r["delta"] in (0, 0.0, None) for r in c["rows"])


def test_competition_is_json_safe(client):
    r = client.get("/api/v1/lab/competition")
    assert r.status_code == 200
    team = r.json()["rounds"][0]["teams"][0]
    assert team["report"]["metrics"]["sharpe"] is None  # NaN cleaned
    assert "_report" not in team["report"]
    assert "pnl" not in team["rescue_pool"][0]


def test_trials_by_scope(client):
    scopes = {s["scope"]: s for s in client.get("/api/v1/lab/trials").json()["scopes"]}
    assert scopes["competition"]["passed"] == 1 and scopes["default"]["n"] == 1


def test_parse_endpoint(client):
    ok = client.post("/api/v1/lab/parse", json={"expression": "a = ts_mean(returns, 20); rank(a)"}).json()
    assert ok["ok"] and "returns" in ok["fields"] and "a" not in ok["fields"]
    bad = client.post("/api/v1/lab/parse", json={"expression": "rank(close"}).json()
    assert not bad["ok"] and bad["error"]


def test_reference_endpoints(client):
    cfg = client.get("/api/v1/lab/config").json()
    assert cfg["gate_invariants"]["sharpe_min"] == 1.25
    ops = client.get("/api/v1/operators").json()
    assert ops["operators"] and all(o["category"] != "Other" for o in ops["operators"])
    assert "close" in ops["fields"]
    assert client.get("/api/v1/lab/teams").json()["teams"]
    assert "entries" in client.get("/api/v1/lab/risk-register").json()
    assert "records" in client.get("/api/v1/lab/calibration").json()
    assert client.get("/api/v1/lab/overview").json()["runs"] >= 0
    assert client.get("/api/v1/lab/research").status_code == 200


def test_research_rejects_unknown_script(client):
    assert client.post("/api/v1/lab/research/rm", json={}).status_code == 404


def test_site_shell_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "Web Studio" in r.text
    for f in ("app.js", "views.js", "agents-view.js", "style.css"):
        assert client.get(f"/static/{f}").status_code == 200
