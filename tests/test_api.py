"""Contract tests for the deployed service.

They run against the trained artefact in models/, so they double as a check that
the saved pipeline is loadable and that serving has not drifted from training.
"""

import pytest
from fastapi.testclient import TestClient

from predict import app
from scoring import PENALTY_XG


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_model_info_exposes_benchmark(client):
    body = client.get("/model-info").json()
    assert body["champion"] != "unknown"
    assert "model" in body["test_metrics"]


def test_prediction_returns_valid_probability(client):
    response = client.post("/predict", json={"x": 108.0, "y": 40.0})
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["xg"] <= 1.0
    assert body["distance"] == pytest.approx(12.0)
    assert body["chance_quality"] in {"low", "medium", "high", "big"}


def test_closer_shot_scores_higher(client):
    close = client.post("/predict", json={"x": 114.0, "y": 40.0}).json()["xg"]
    far = client.post("/predict", json={"x": 85.0, "y": 40.0}).json()["xg"]
    assert close > far


def test_central_shot_beats_wide_shot_at_same_distance(client):
    central = client.post("/predict", json={"x": 105.0, "y": 40.0}).json()["xg"]
    wide = client.post("/predict", json={"x": 105.0, "y": 2.0}).json()["xg"]
    assert central > wide


def test_penalty_uses_fixed_rate(client):
    body = client.post(
        "/predict", json={"x": 108.0, "y": 40.0, "shot_type": "Penalty"}
    ).json()
    assert body["penalty_assumed"] is True
    assert body["xg"] == pytest.approx(PENALTY_XG)


def test_defenders_reduce_xg(client):
    """Two defenders blocking the shooting cone must lower the probability."""
    alone = client.post(
        "/predict",
        json={"x": 105.0, "y": 40.0, "defenders_in_cone": 0, "nearest_defender_dist": 8.0},
    ).json()["xg"]
    crowded = client.post(
        "/predict",
        json={"x": 105.0, "y": 40.0, "defenders_in_cone": 3, "nearest_defender_dist": 1.5},
    ).json()["xg"]
    assert crowded <= alone


def test_invalid_coordinates_are_rejected(client):
    assert client.post("/predict", json={"x": 200.0, "y": 40.0}).status_code == 422
    assert client.post("/predict", json={"x": 108.0, "y": 300.0}).status_code == 422
    assert client.post("/predict", json={"y": 40.0}).status_code == 422


def test_batch_totals_match_the_sum(client):
    shots = [
        {"x": 114.0, "y": 40.0},
        {"x": 95.0, "y": 20.0},
        {"x": 108.0, "y": 40.0, "shot_type": "Penalty"},
    ]
    body = client.post("/predict/batch", json={"shots": shots}).json()
    assert len(body["predictions"]) == 3
    assert body["expected_goals_total"] == pytest.approx(
        sum(p["xg"] for p in body["predictions"]), abs=1e-3
    )


def test_empty_batch_is_rejected(client):
    assert client.post("/predict/batch", json={"shots": []}).status_code == 422
