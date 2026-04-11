"""
API contract tests for the GNN Recommender.

Tests cover:
- Health and root endpoints
- Recommendation endpoint (with and without model)
- Item detail and similar items endpoints
- Cold start endpoint
- Metrics endpoint
- Language support (English & Tamil)
- Error handling (unknown user/item)
"""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.api import app


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


# ── Meta Endpoints ──────────────────────────────────────────────────


def test_root(client: TestClient):
    r = client.get("/")
    assert r.status_code == 200
    body = r.json()
    assert "version" in body
    assert "docs" in body
    assert "cache_stats" in body


def test_health(client: TestClient):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] in ("ok", "degraded")
    assert "model_loaded" in body


def test_metrics(client: TestClient):
    r = client.get("/metrics")
    assert r.status_code == 200
    body = r.json()
    assert "cache" in body
    assert "config" in body


# ── Recommendation Endpoints ────────────────────────────────────────


def test_recommend_contract(client: TestClient):
    r = client.get("/recommend", params={"user_id": 1, "top_k": 5, "lang": "en"})
    if not Path("models/saved_model.pt").is_file():
        assert r.status_code == 503
        return
    assert r.status_code == 200
    data = r.json()
    assert data["user_id"] == 1
    assert data["lang"] == "en"
    assert isinstance(data["recommendations"], list)
    for item in data["recommendations"]:
        assert "item_id" in item
        assert "title" in item
        assert "title_en" in item
        assert "score" in item
        assert "reason" in item


def test_recommend_tamil_lang(client: TestClient):
    if not Path("models/saved_model.pt").is_file():
        pytest.skip("no checkpoint")
    r = client.get("/recommend", params={"user_id": 1, "top_k": 3, "lang": "ta"})
    assert r.status_code == 200
    assert r.json()["lang"] == "ta"


def test_recommend_unknown_user(client: TestClient):
    if not Path("models/saved_model.pt").is_file():
        pytest.skip("no checkpoint")
    r = client.get("/recommend", params={"user_id": 999_999, "top_k": 5})
    assert r.status_code == 404


# ── Item Endpoints ──────────────────────────────────────────────────


def test_item_detail(client: TestClient):
    if not Path("models/saved_model.pt").is_file():
        pytest.skip("no checkpoint")
    r = client.get("/items/1", params={"lang": "en"})
    assert r.status_code == 200
    data = r.json()
    assert data["item_id"] == 1
    assert "title" in data
    assert "title_en" in data
    assert isinstance(data["genres"], list)
    assert "in_training_graph" in data
    assert data["lang"] == "en"


def test_item_similar(client: TestClient):
    if not Path("models/saved_model.pt").is_file():
        pytest.skip("no checkpoint")
    r = client.get("/items/1/similar", params={"top_k": 5, "lang": "en"})
    assert r.status_code == 200
    data = r.json()
    assert data["item_id"] == 1
    assert data["lang"] == "en"
    assert len(data["similar"]) <= 5
    for row in data["similar"]:
        assert row["item_id"] != 1
        assert "title_en" in row
        assert "genres" in row
        assert "score" in row


def test_item_unknown(client: TestClient):
    if not Path("models/saved_model.pt").is_file():
        pytest.skip("no checkpoint")
    r = client.get("/items/999999")
    assert r.status_code == 404


# ── Cold Start Endpoint ─────────────────────────────────────────────


def test_cold_start_no_genres(client: TestClient):
    if not Path("models/saved_model.pt").is_file():
        pytest.skip("no checkpoint")
    r = client.get("/cold-start/recommend", params={"top_k": 5})
    assert r.status_code == 200
    data = r.json()
    assert data["strategy"] == "popularity"
    assert len(data["recommendations"]) <= 5


def test_cold_start_with_genres(client: TestClient):
    if not Path("models/saved_model.pt").is_file():
        pytest.skip("no checkpoint")
    r = client.get(
        "/cold-start/recommend",
        params={"genres": "Action,Comedy", "top_k": 5},
    )
    assert r.status_code == 200
    data = r.json()
    assert data["strategy"] == "genre_popularity"
    assert "Action" in data["preferred_genres"]


# ── Caching Behavior ────────────────────────────────────────────────


def test_cache_populated(client: TestClient):
    if not Path("models/saved_model.pt").is_file():
        pytest.skip("no checkpoint")
    # First request
    client.get("/recommend", params={"user_id": 1, "top_k": 3})
    # Second request (should hit cache)
    r = client.get("/recommend", params={"user_id": 1, "top_k": 3})
    assert r.status_code == 200
