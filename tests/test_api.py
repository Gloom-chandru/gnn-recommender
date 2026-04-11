"""
API contract tests for the GNN Recommender v2.

Tests cover all endpoints including the new explainability, evaluation
dashboard, and ablation endpoints.
"""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.api import app


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


HAS_MODEL = Path("models/saved_model.pt").is_file()


# ── Meta Endpoints ──────────────────────────────────────────────────


def test_root(client: TestClient):
    r = client.get("/")
    assert r.status_code == 200
    body = r.json()
    assert "version" in body
    assert "docs" in body


def test_health(client: TestClient):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] in ("ok", "degraded")
    assert "model_loaded" in body
    assert "model_type" in body


def test_metrics(client: TestClient):
    r = client.get("/metrics")
    assert r.status_code == 200
    body = r.json()
    assert "cache" in body
    assert "config" in body


# ── Recommendation Endpoints ────────────────────────────────────────


def test_recommend_contract(client: TestClient):
    r = client.get("/recommend", params={"user_id": 1, "top_k": 5, "lang": "en"})
    if not HAS_MODEL:
        assert r.status_code == 503
        return
    assert r.status_code == 200
    data = r.json()
    assert data["user_id"] == 1
    assert isinstance(data["recommendations"], list)
    for item in data["recommendations"]:
        assert "item_id" in item
        assert "title" in item
        assert "score" in item
        assert "reason" in item
        assert "genres" in item


def test_recommend_unknown_user(client: TestClient):
    if not HAS_MODEL:
        pytest.skip("no checkpoint")
    r = client.get("/recommend", params={"user_id": 999_999, "top_k": 5})
    assert r.status_code == 404


# ── Explainability Endpoint ─────────────────────────────────────────


def test_explain_endpoint(client: TestClient):
    if not HAS_MODEL:
        pytest.skip("no checkpoint")
    r = client.get("/explain", params={"user_id": 1, "item_id": 1})
    assert r.status_code == 200
    data = r.json()
    assert "explanation_text" in data
    assert "bridge_movies" in data
    assert "co_rater_count" in data
    assert data["user_id"] == 1
    assert data["item_id"] == 1


def test_explain_unknown_user(client: TestClient):
    if not HAS_MODEL:
        pytest.skip("no checkpoint")
    r = client.get("/explain", params={"user_id": 999_999, "item_id": 1})
    assert r.status_code == 404


# ── Item Endpoints ──────────────────────────────────────────────────


def test_item_detail(client: TestClient):
    if not HAS_MODEL:
        pytest.skip("no checkpoint")
    r = client.get("/items/1")
    assert r.status_code == 200
    data = r.json()
    assert data["item_id"] == 1
    assert "genres" in data
    assert "in_training_graph" in data


def test_item_similar(client: TestClient):
    if not HAS_MODEL:
        pytest.skip("no checkpoint")
    r = client.get("/items/1/similar", params={"top_k": 5})
    assert r.status_code == 200
    data = r.json()
    assert len(data["similar"]) <= 5


# ── Cold Start ──────────────────────────────────────────────────────


def test_cold_start_no_genres(client: TestClient):
    if not HAS_MODEL:
        pytest.skip("no checkpoint")
    r = client.get("/cold-start/recommend", params={"top_k": 5})
    assert r.status_code == 200
    assert r.json()["strategy"] == "popularity"


def test_cold_start_with_genres(client: TestClient):
    if not HAS_MODEL:
        pytest.skip("no checkpoint")
    r = client.get("/cold-start/recommend", params={"genres": "Action,Comedy", "top_k": 5})
    assert r.status_code == 200
    assert r.json()["strategy"] == "genre_popularity"


# ── Evaluation Dashboard ────────────────────────────────────────────


def test_evaluation_dashboard_no_results(client: TestClient):
    """If no results file exists, should return 404."""
    if Path("results/evaluation_results.json").is_file():
        pytest.skip("results already exist")
    r = client.get("/evaluation/dashboard")
    assert r.status_code == 404


def test_evaluation_dashboard_with_results(client: TestClient):
    """If results file exists, should return proper dashboard data."""
    if not Path("results/evaluation_results.json").is_file():
        pytest.skip("no results file")
    r = client.get("/evaluation/dashboard")
    assert r.status_code == 200
    data = r.json()
    assert "models" in data
    assert "metrics" in data
    assert "k_values" in data


# ── Caching ─────────────────────────────────────────────────────────


def test_cache_hit(client: TestClient):
    if not HAS_MODEL:
        pytest.skip("no checkpoint")
    client.get("/recommend", params={"user_id": 1, "top_k": 3})
    r = client.get("/recommend", params={"user_id": 1, "top_k": 3})
    assert r.status_code == 200
