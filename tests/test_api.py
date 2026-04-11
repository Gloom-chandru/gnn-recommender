from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.api import app


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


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


def test_recommend_contract(client: TestClient):
    r = client.get("/recommend", params={"user_id": 1, "top_k": 5})
    if not Path("models/saved_model.pt").is_file():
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


def test_recommend_unknown_user(client: TestClient):
    if not Path("models/saved_model.pt").is_file():
        pytest.skip("no checkpoint")
    r = client.get("/recommend", params={"user_id": 999_999, "top_k": 5})
    assert r.status_code == 404


def test_item_detail(client: TestClient):
    if not Path("models/saved_model.pt").is_file():
        pytest.skip("no checkpoint")
    r = client.get("/items/1")
    assert r.status_code == 200
    data = r.json()
    assert data["item_id"] == 1
    assert "title" in data
    assert isinstance(data["genres"], list)
    assert "in_training_graph" in data


def test_item_similar(client: TestClient):
    if not Path("models/saved_model.pt").is_file():
        pytest.skip("no checkpoint")
    r = client.get("/items/1/similar", params={"top_k": 5})
    assert r.status_code == 200
    data = r.json()
    assert data["item_id"] == 1
    assert len(data["similar"]) <= 5
    for row in data["similar"]:
        assert row["item_id"] != 1
        assert "genres" in row
        assert "score" in row


def test_item_unknown(client: TestClient):
    if not Path("models/saved_model.pt").is_file():
        pytest.skip("no checkpoint")
    r = client.get("/items/999999")
    assert r.status_code == 404
