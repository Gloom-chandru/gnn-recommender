"""
Comprehensive test suite for the GNN Recommender API.

Tests cover:
- Health and meta endpoints
- Recommendation endpoints
- Item detail and similarity endpoints
- Explainability endpoint (with attention data)
- Cold start recommendations
- Evaluation dashboard parsing
- Error handling and edge cases
"""

import json
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# Ensure project root is on path
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))


@pytest.fixture
def mock_service():
    """Create a mock RecommenderService to avoid loading heavy model files."""
    svc = MagicMock()
    svc.loaded = True
    svc.num_users = 100
    svc.num_items = 200
    svc.embedding_dim = 32
    svc._user_map = {1: 0, 2: 1, 3: 2}
    svc._item_map = {101: 100, 102: 101, 103: 102}
    svc._titles_en = {101: "Toy Story (1995)", 102: "Jumanji (1995)", 103: "Heat (1995)"}
    svc._titles_ta = {}
    svc._item_genres = {101: ["Animation", "Comedy"], 102: ["Adventure"], 103: ["Action", "Crime"]}
    svc._release_date = {101: "01-Jan-1995", 102: "01-Jan-1995", 103: "01-Jan-1995"}
    svc._embeddings = None
    svc._df = None
    svc._edge_index = None

    svc.recommend.return_value = [
        (101, "Toy Story (1995)", None, 0.95, "Test reason"),
        (102, "Jumanji (1995)", None, 0.90, "Another reason"),
    ]
    svc.explain_recommendation.return_value = "Recommended because of embedding similarity"
    svc.item_catalog_row.return_value = ("Toy Story (1995)", None, ["Animation"], "01-Jan-1995")
    svc.item_in_graph.return_value = True
    svc.similar_items.return_value = [
        (102, "Jumanji (1995)", None, 0.88, ["Adventure"]),
    ]
    svc.cold_start_recommend.return_value = [
        (101, "Popular: Toy Story (1995)"),
    ]
    svc._co_rater_count.return_value = 5
    svc._item_raters = {101: {1, 2, 3}, 102: {1, 2}, 103: {2, 3}}
    return svc


@pytest.fixture
def client(mock_service):
    """Create a FastAPI test client with mocked service."""
    from fastapi.testclient import TestClient

    with patch("backend.api.get_recommender", return_value=mock_service):
        with patch("backend.api.init_recommender", return_value=mock_service):
            from backend.api import app
            yield TestClient(app)


class TestHealthEndpoint:
    def test_health_ok(self, client, mock_service):
        with patch("backend.api.get_recommender", return_value=mock_service):
            resp = client.get("/health")
            assert resp.status_code == 200
            data = resp.json()
            assert data["status"] == "ok"
            assert data["model_loaded"] is True
            assert data["num_users"] == 100
            assert data["num_items"] == 200

    def test_root_endpoint(self, client):
        resp = client.get("/")
        assert resp.status_code == 200
        data = resp.json()
        assert "name" in data
        assert "version" in data
        assert "docs" in data


class TestRecommendEndpoint:
    def test_basic_recommendation(self, client, mock_service):
        with patch("backend.api.require_recommender", return_value=mock_service):
            resp = client.get("/recommend", params={"user_id": 1, "top_k": 2})
            assert resp.status_code == 200
            data = resp.json()
            assert data["user_id"] == 1
            assert len(data["recommendations"]) == 2
            assert data["recommendations"][0]["item_id"] == 101
            assert data["recommendations"][0]["score"] == 0.95

    def test_recommendation_with_lang(self, client, mock_service):
        with patch("backend.api.require_recommender", return_value=mock_service):
            resp = client.get("/recommend", params={"user_id": 1, "top_k": 2, "lang": "en"})
            assert resp.status_code == 200

    def test_invalid_user_id(self, client, mock_service):
        mock_service.recommend.side_effect = ValueError("Unknown user_id=999")
        with patch("backend.api.require_recommender", return_value=mock_service):
            resp = client.get("/recommend", params={"user_id": 999})
            assert resp.status_code == 404


class TestExplainEndpoint:
    def test_explain_returns_data(self, client, mock_service):
        with patch("backend.api.require_recommender", return_value=mock_service):
            resp = client.get("/explain", params={"user_id": 1, "item_id": 101})
            assert resp.status_code == 200
            data = resp.json()
            assert data["user_id"] == 1
            assert data["item_id"] == 101
            assert "explanation_text" in data
            assert "bridge_movies" in data
            assert "co_rater_count" in data
            assert "user_attention_neighbors" in data
            assert "item_attention_neighbors" in data

    def test_explain_unknown_user(self, client, mock_service):
        mock_service._user_map = {1: 0}  # user 999 not in map
        with patch("backend.api.require_recommender", return_value=mock_service):
            resp = client.get("/explain", params={"user_id": 999, "item_id": 101})
            assert resp.status_code == 404


class TestItemEndpoints:
    def test_get_item_detail(self, client, mock_service):
        with patch("backend.api.require_recommender", return_value=mock_service):
            resp = client.get("/items/101")
            assert resp.status_code == 200
            data = resp.json()
            assert data["item_id"] == 101
            assert "title" in data
            assert "genres" in data
            assert data["in_training_graph"] is True

    def test_get_item_unknown(self, client, mock_service):
        mock_service.item_catalog_row.side_effect = ValueError("Unknown item_id=9999")
        with patch("backend.api.require_recommender", return_value=mock_service):
            resp = client.get("/items/9999")
            assert resp.status_code == 404

    def test_get_similar_items(self, client, mock_service):
        with patch("backend.api.require_recommender", return_value=mock_service):
            resp = client.get("/items/101/similar", params={"top_k": 5})
            assert resp.status_code == 200
            data = resp.json()
            assert "similar" in data
            assert len(data["similar"]) >= 1


class TestColdStartEndpoint:
    def test_cold_start_with_genres(self, client, mock_service):
        with patch("backend.api.require_recommender", return_value=mock_service):
            resp = client.get("/cold-start/recommend", params={"genres": "Action,Comedy", "top_k": 5})
            assert resp.status_code == 200
            data = resp.json()
            assert data["strategy"] == "genre_popularity"
            assert "Action" in data["preferred_genres"]
            assert len(data["recommendations"]) >= 1

    def test_cold_start_no_genres(self, client, mock_service):
        with patch("backend.api.require_recommender", return_value=mock_service):
            resp = client.get("/cold-start/recommend")
            assert resp.status_code == 200
            data = resp.json()
            assert data["strategy"] == "popularity"


class TestEvaluationDashboard:
    def test_dashboard_with_results(self, client, tmp_path):
        """Test dashboard endpoint with mock evaluation results."""
        results = {
            "GAT (legacy)": [
                {"Precision@5": 0.1, "Recall@5": 0.05, "NDCG@5": 0.08, "HitRate@5": 0.4, "MRR@5": 0.2, "MAP@5": 0.1, "Coverage@5": 0.3},
                {"Precision@10": 0.08, "Recall@10": 0.1, "NDCG@10": 0.12, "HitRate@10": 0.5, "MRR@10": 0.25, "MAP@10": 0.15, "Coverage@10": 0.4},
            ],
            "Popularity": [
                {"Precision@5": 0.12, "Recall@5": 0.06, "NDCG@5": 0.1, "HitRate@5": 0.45, "MRR@5": 0.3, "MAP@5": 0.12, "Coverage@5": 0.02},
                {"Precision@10": 0.1, "Recall@10": 0.12, "NDCG@10": 0.15, "HitRate@10": 0.6, "MRR@10": 0.35, "MAP@10": 0.18, "Coverage@10": 0.03},
            ],
        }

        results_file = tmp_path / "evaluation_results.json"
        results_file.write_text(json.dumps(results, indent=2))

        with patch("backend.api.settings") as mock_settings:
            mock_settings.results_dir = tmp_path
            mock_settings.api_key = ""
            mock_settings.api_key_header = "X-API-Key"
            resp = client.get("/evaluation/dashboard")
            assert resp.status_code == 200
            data = resp.json()
            assert "models" in data
            assert "metrics" in data
            assert len(data["metrics"]) == 4
            assert data["best_model"] == "Popularity"

    def test_dashboard_no_results(self, client, tmp_path):
        """Test dashboard when no results file exists."""
        with patch("backend.api.settings") as mock_settings:
            mock_settings.results_dir = tmp_path
            mock_settings.api_key = ""
            mock_settings.api_key_header = "X-API-Key"
            resp = client.get("/evaluation/dashboard")
            assert resp.status_code == 404


class TestMetricsEndpoint:
    def test_api_metrics(self, client):
        resp = client.get("/metrics")
        assert resp.status_code == 200
        data = resp.json()
        assert "cache" in data
        assert "config" in data
        assert "hits" in data["cache"]
        assert "misses" in data["cache"]
