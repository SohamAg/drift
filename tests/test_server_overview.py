"""Server-level test for /api/overview, the portfolio-rollup dashboard.

Exercises the real endpoint chain (adapter-demo -> save-run -> overview)
rather than hand-crafting result JSON — proves the rollup correctly reads
what the app itself actually writes, not just a guessed shape. No LLM
needed: the bundled ticket_triage graph + judge="off" is deterministic.
"""
from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import drift.server as server_module
from drift.server import create_app


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    # Redirect results/ to a tmp dir so this test never reads or writes
    # into the repo's real results/ tree.
    monkeypatch.setattr(server_module, "RESULTS_DIR", tmp_path / "results")
    return TestClient(create_app())


def _run_adapter(client: TestClient, max_perturbations: int = 3) -> dict:
    resp = client.post(
        "/api/adapter-demo",
        json={
            "graph_name": "ticket_triage",
            "intensity": "light",
            "seed": 7,
            "max_perturbations": max_perturbations,
            "judge": "off",
            "divergence_mode": "exact",
        },
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


def _save(client: TestClient, data: dict, group: str, name: str) -> None:
    resp = client.post(
        "/api/save-run",
        json={"data": data, "group": group, "name": name},
    )
    assert resp.status_code == 200, resp.text


def test_overview_empty_when_no_results(client: TestClient) -> None:
    data = client.get("/api/overview").json()
    assert data["totals"]["runs"] == 0
    assert data["totals"]["systems"] == 0
    assert data["systems"] == []
    assert data["findings"] == []


def test_overview_rolls_up_a_saved_adapter_run(client: TestClient) -> None:
    run = _run_adapter(client)
    _save(client, run, group="my_system", name="run1.json")

    data = client.get("/api/overview").json()
    assert data["totals"]["systems"] == 1
    # report.load_run treats one saved adapter-demo response as a single
    # "question" — n_runs = 1 baseline + len(perturbations).
    assert data["totals"]["runs"] == 1 + len(run["perturbations"])
    assert len(data["systems"]) == 1
    sysrow = data["systems"][0]
    assert sysrow["group"] == "my_system"
    assert sysrow["n_files"] == 1


def test_overview_sums_multiple_files_in_the_same_group(client: TestClient) -> None:
    run1 = _run_adapter(client)
    run2 = _run_adapter(client)
    _save(client, run1, group="same_system", name="a.json")
    _save(client, run2, group="same_system", name="b.json")

    data = client.get("/api/overview").json()
    assert data["totals"]["systems"] == 1
    sysrow = data["systems"][0]
    assert sysrow["n_files"] == 2
    assert sysrow["n_runs"] == data["totals"]["runs"]


def test_overview_separates_distinct_groups(client: TestClient) -> None:
    run1 = _run_adapter(client)
    run2 = _run_adapter(client)
    _save(client, run1, group="system_a", name="a.json")
    _save(client, run2, group="system_b", name="b.json")

    data = client.get("/api/overview").json()
    assert data["totals"]["systems"] == 2
    groups = {s["group"] for s in data["systems"]}
    assert groups == {"system_a", "system_b"}


def test_overview_skips_non_adapter_shaped_json(
    client: TestClient, tmp_path: Path
) -> None:
    results_dir = tmp_path / "results"
    results_dir.mkdir(parents=True)
    (results_dir / "not_a_run.json").write_text('{"hello": "world"}', encoding="utf-8")

    data = client.get("/api/overview").json()
    # Doesn't crash, doesn't count the file — report.load_run's
    # NotADriftRun is swallowed, not surfaced as an error to the caller.
    assert data["totals"]["runs"] == 0
    assert data["systems"] == []


def test_overview_finding_source_path_is_openable_in_results_viewer(
    client: TestClient,
) -> None:
    run = _run_adapter(client, max_perturbations=10)
    _save(client, run, group="findings_check", name="r.json")

    overview = client.get("/api/overview").json()
    for f in overview["findings"]:
        resp = client.get(f"/api/results/{f['source_path']}")
        assert resp.status_code == 200


def test_overview_breaks_perturbations_down_by_fault_layer(client: TestClient) -> None:
    run = _run_adapter(client, max_perturbations=5)
    # a saved run that also carries a tool fault and a control-flow fault that did not land
    run["perturbations"] += [
        {"event_name": "AutoChaos.tool_error[lookup]", "fault_layer": "tool", "fault_fired": True,
         "crashed": True, "diverged": False, "coordination_findings": [], "judge_findings": [], "trace": []},
        {"event_name": "AutoChaos.skip_node[reply]", "fault_layer": "flow", "fault_fired": False,
         "crashed": False, "diverged": False, "coordination_findings": [], "judge_findings": [], "trace": []},
    ]
    _save(client, run, group="sys", name="a.json")
    _save(client, run, group="sys", name="b.json")
    layers = {r["layer"]: r for r in client.get("/api/overview").json()["layers"]}
    assert [*layers] == ["state", "tool", "flow"]
    assert layers["tool"]["n"] == 2 and layers["tool"]["crashed"] == 2  # summed over both files
    assert layers["flow"]["not_applied"] == 2 and layers["flow"]["unchanged"] == 0
    n_state = len(run["perturbations"]) - 2
    assert layers["state"]["n"] == 2 * n_state


def test_overview_layers_empty_without_results(client: TestClient) -> None:
    assert client.get("/api/overview").json()["layers"] == []


def test_installed_layout_targets_is_empty_with_a_note(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    real_import = builtins.__import__

    def no_targets(name, *a, **k):
        if name == "targets":
            raise ImportError("no examples/ in an installed drift")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_targets)
    r = client.get("/api/targets")
    assert r.status_code == 200
    assert r.json()["targets"] == [] and "checkout" in r.json()["note"]


def test_web_assets_ship_inside_the_package() -> None:
    assert (server_module.WEB_DIR / "index.html").is_file()
    assert server_module.WEB_DIR.parent == Path(server_module.__file__).resolve().parent
    tomllib = pytest.importorskip("tomllib")  # 3.11+

    pyproject = Path(server_module.__file__).resolve().parents[2] / "pyproject.toml"
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    assert "web/*.js" in data["tool"]["setuptools"]["package-data"]["drift"]


def test_overview_sums_tokens_only_over_files_that_recorded_them(client: TestClient) -> None:
    run = _run_adapter(client)             # a deterministic graph: no model, no tokens
    assert run.get("token_usage") is None
    _save(client, run, group="no_model", name="a")
    with_tokens = dict(run, token_usage={"input_tokens": 900, "output_tokens": 100,
                                         "total_tokens": 1000, "calls": 4})
    _save(client, with_tokens, group="llm_system", name="b")
    _save(client, with_tokens, group="llm_system", name="c")

    data = client.get("/api/overview").json()
    assert data["totals"]["tokens"] == 2000
    assert data["totals"]["files_with_tokens"] == 2
    groups = {s["group"]: s for s in data["systems"]}
    assert groups["llm_system"]["n_tokens"] == 2000
    assert groups["no_model"]["n_tokens"] == 0
    assert {r["name"]: r["n_tokens"] for r in data["runs"]} == {"a.json": None, "b.json": 1000, "c.json": 1000}
