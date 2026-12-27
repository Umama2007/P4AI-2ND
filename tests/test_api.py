"""FastAPI endpoint tests for the Fine Radar dashboard API."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture()
def client() -> TestClient:
    """Create a fresh FastAPI TestClient."""
    return TestClient(app)


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["metrics_ready"] is True
    assert body["predictions_ready"] is True
    assert body["ablation_ready"] is True


def test_dashboard_root_serves_html(client: TestClient) -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "Fine Radar" in resp.text


def test_overview_curves_ablation_and_features(client: TestClient) -> None:
    overview = client.get("/api/overview").json()
    assert overview["ready"] is True
    assert overview["metrics"]["best_model_key"] == "hgb"
    assert overview["queue_stats"]["total_test_tickets"] == 61001

    curves = client.get("/api/curves").json()
    assert curves["ready"] is True
    assert "hgb" in curves["data"]["models"]
    assert "logistic" in curves["data"]["models"]

    cm = client.get("/api/confusion-matrix").json()
    assert cm["ready"] is True
    assert (
        cm["data"]["tn"] + cm["data"]["fp"] + cm["data"]["fn"] + cm["data"]["tp"]
        == 31976
    )

    cal = client.get("/api/calibration").json()
    assert cal["ready"] is True
    assert "hgb" in cal["data"]["models"]

    feats = client.get("/api/features").json()
    assert feats["ready"] is True
    assert len(feats["data"]) == 20

    ablation = client.get("/api/ablation").json()
    assert ablation["ready"] is True
    assert "late_fee" in ablation["data"]["dropped_features"]


def test_queue_filtering_sorting_and_regex_safety(client: TestClient) -> None:
    # Default top-ranked row
    top = client.get("/api/queue?page=1&page_size=5").json()
    assert top["ready"] is True
    assert top["items"][0]["priority_rank"] == 1
    assert top["items"][0]["risk_level"] == "high"

    # Risk bucket counts match overview totals
    high = client.get("/api/queue?risk=high&page=1&page_size=5").json()
    med = client.get("/api/queue?risk=medium&page=1&page_size=5").json()
    low = client.get("/api/queue?risk=low&page=1&page_size=5").json()
    assert high["total"] + med["total"] + low["total"] == 61001

    # Literal search with regex metacharacter must not raise 500
    special = client.get("/api/queue?search=[invalid").json()
    assert special["ready"] is True
    assert special["total"] == 0

    # Descending sort puts rank 61001 first
    desc = client.get(
        "/api/queue?sort=priority_rank&order=desc&page=1&page_size=5"
    ).json()
    assert desc["items"][0]["priority_rank"] == 61001


def test_predict_endpoint_validation(client: TestClient) -> None:
    # Invalid ISO date should return 422 cleanly
    bad_date = client.post(
        "/api/predict",
        json={"ticket_issued_date": "not-a-date"},
    )
    assert bad_date.status_code == 422

    # Valid ticket returns bounded probability & risk badge when model is present
    health = client.get("/api/health").json()
    if not health["model_ready"]:
        pytest.skip("Saved model not present locally.")

    resp = client.post(
        "/api/predict",
        json={
            "agency_name": "Buildings, Safety Engineering & Env Department",
            "disposition": "Responsible by Default",
            "violation_code": "9-1-36(a)",
            "ticket_issued_date": "2014-06-15",
            "hearing_date": " ",
            "fine_amount": 250.0,
            "late_fee": 25.0,
            "discount_amount": 0.0,
            "admin_fee": 20.0,
            "state_fee": 10.0,
            "clean_up_cost": 0.0,
            "lat": 42.38,
            "lon": -83.10,
            "state": "MI",
            "country": "USA",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert 0.0 <= body["probability_paid_on_time"] <= 1.0
    assert body["risk_level"] in {"high", "medium", "low"}
    assert body["total_fee"] == pytest.approx(305.0)
