"""/api/adapter-demo takes max_concurrency and the result records it."""
from __future__ import annotations

from fastapi.testclient import TestClient

from drift.server import create_app


def _post(client: TestClient, **kw):
    body = {"graph_name": "ticket_triage", "intensity": "aggressive", "max_perturbations": 2,
            "judge": "off", "perturbation_rollouts": 2, **kw}
    return client.post("/api/adapter-demo", json=body)


def test_concurrency_is_passed_through_and_recorded() -> None:
    client = TestClient(create_app())
    resp = _post(client, max_concurrency=2)
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["max_concurrency"] == 2
    assert all(p["n_rollouts"] == 2 for p in data["perturbations"])


def test_default_is_one() -> None:
    resp = _post(TestClient(create_app()))
    assert resp.status_code == 200, resp.text
    assert resp.json()["max_concurrency"] == 1


def test_out_of_range_is_rejected() -> None:
    client = TestClient(create_app())
    assert _post(client, max_concurrency=0).status_code == 422
    assert _post(client, max_concurrency=9).status_code == 422
