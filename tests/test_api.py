import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    artifacts = tmp_path_factory.mktemp("artifacts")
    import sentinel.api.service as service
    from sentinel.api import main as api_main

    # Bootstrap into a temp dir, skipping the (slow) offline eval suite.
    api_main.state = service.AppState(artifacts_dir=artifacts, run_evals=False)
    with TestClient(api_main.app) as c:
        yield c


def test_health(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert body["n_alerts"] > 0


def test_alerts_hide_raw_ground_truth(client):
    alerts = client.get("/api/alerts").json()
    assert alerts
    assert "_true_label" not in alerts[0]
    assert "ground_truth_label" in alerts[0]


def test_full_investigation_flow(client):
    alert_id = client.get("/api/alerts").json()[0]["alert_id"]

    inv = client.post(f"/api/alerts/{alert_id}/investigate").json()
    assert inv["status"] == "pending_review"
    assert inv["narrative"]
    assert inv["critic_report"]["passed"] is True

    inv_id = inv["investigation_id"]
    final = client.post(
        f"/api/investigations/{inv_id}/decision",
        json={"action": "dismiss", "note": "test", "analyst": "pytest"},
    ).json()
    assert final["status"] == "closed"

    # Alert status reflects the disposition.
    alert = client.get(f"/api/alerts/{alert_id}").json()
    assert alert["status"] == "closed"


def test_network_endpoint(client):
    alerts = client.get("/api/alerts").json()
    sender = alerts[0]["sender"]
    net = client.get(f"/api/accounts/{sender}/network").json()
    assert net["center"] == sender
    assert net["nodes"] and net["edges"]


def test_metrics_endpoint(client):
    body = client.get("/api/metrics").json()
    assert "detection" in body
    assert body["detection"]["combined"]["roc_auc"] > 0
