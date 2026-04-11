"""
Unit tests for GAT attention extraction and explainability.
"""

import pytest
import torch

from backend.attention_extractor import (
    AttentionEdge,
    NodeAttentionProfile,
    extract_attention_weights,
    get_node_attention_profile,
    explain_with_attention,
    attention_to_json,
    _format_attention_explanation,
)


@pytest.fixture
def sample_attention_edges():
    """Create sample attention edge data for testing."""
    layer0 = [
        AttentionEdge(source_node=0, target_node=1, weight=0.3, layer=0),
        AttentionEdge(source_node=2, target_node=1, weight=0.5, layer=0),
        AttentionEdge(source_node=3, target_node=1, weight=0.2, layer=0),
        AttentionEdge(source_node=1, target_node=0, weight=0.4, layer=0),
        AttentionEdge(source_node=2, target_node=0, weight=0.6, layer=0),
        AttentionEdge(source_node=0, target_node=2, weight=0.7, layer=0),
        AttentionEdge(source_node=1, target_node=2, weight=0.3, layer=0),
    ]
    layer1 = [
        AttentionEdge(source_node=0, target_node=1, weight=0.45, layer=1),
        AttentionEdge(source_node=2, target_node=1, weight=0.35, layer=1),
        AttentionEdge(source_node=3, target_node=1, weight=0.20, layer=1),
        AttentionEdge(source_node=1, target_node=0, weight=0.55, layer=1),
        AttentionEdge(source_node=2, target_node=0, weight=0.45, layer=1),
    ]
    return [layer0, layer1]


class TestNodeAttentionProfile:
    def test_last_layer_default(self, sample_attention_edges):
        profile = get_node_attention_profile(sample_attention_edges, node_idx=1, top_k=3)
        assert profile.node_id == 1
        assert len(profile.neighbors) > 0
        assert len(profile.top_k_neighbors) <= 3
        # Verify highest attention neighbor is first
        if len(profile.neighbors) > 1:
            assert profile.neighbors[0][1] >= profile.neighbors[1][1]

    def test_specific_layer(self, sample_attention_edges):
        profile = get_node_attention_profile(sample_attention_edges, node_idx=1, top_k=3, layer=0)
        assert profile.node_id == 1
        # Layer 0 has 3 incoming edges to node 1: (0->1, 2->1, 3->1)
        assert len(profile.neighbors) == 3

    def test_no_incoming_edges(self, sample_attention_edges):
        profile = get_node_attention_profile(sample_attention_edges, node_idx=99, top_k=3)
        assert profile.node_id == 99
        assert len(profile.neighbors) == 0
        assert profile.total_attention == 0.0

    def test_total_attention(self, sample_attention_edges):
        profile = get_node_attention_profile(sample_attention_edges, node_idx=0, top_k=5, layer=0)
        expected_total = 0.4 + 0.6  # nodes 1 and 2 point to node 0 in layer 0
        assert profile.total_attention == pytest.approx(expected_total)


class TestExplainWithAttention:
    def test_basic_explanation(self, sample_attention_edges):
        result = explain_with_attention(
            sample_attention_edges,
            user_node_idx=0,
            item_node_idx=1,
            top_k=3,
        )
        assert "user_node" in result
        assert "item_node" in result
        assert "user_top_neighbors" in result
        assert "item_top_neighbors" in result
        assert "shared_neighbors" in result
        assert "explanation_text" in result
        assert result["user_node"] == 0
        assert result["item_node"] == 1

    def test_with_node_labels(self, sample_attention_edges):
        labels = {0: "User 1", 1: "Toy Story", 2: "User 2", 3: "Jumanji"}
        result = explain_with_attention(
            sample_attention_edges, 0, 1,
            node_labels=labels, top_k=3,
        )
        # Check labels appear in output
        for n in result["user_top_neighbors"]:
            assert n["label"] in labels.values() or n["label"].startswith("node_")

    def test_shared_neighbors_found(self, sample_attention_edges):
        # Node 2 should appear as a bridge: it connects to both node 0 and node 1
        result = explain_with_attention(
            sample_attention_edges, 0, 1, top_k=5,
        )
        shared_node_ids = {s["node"] for s in result["shared_neighbors"]}
        assert 2 in shared_node_ids  # Node 2 influences both 0 and 1


class TestAttentionToJson:
    def test_basic_export(self, sample_attention_edges):
        result = attention_to_json(sample_attention_edges)
        assert "nodes" in result
        assert "edges" in result
        assert len(result["nodes"]) > 0
        assert len(result["edges"]) > 0

    def test_threshold_filtering(self, sample_attention_edges):
        # All edges included
        all_edges = attention_to_json(sample_attention_edges, threshold=0.0)
        # Only high-weight edges
        high_edges = attention_to_json(sample_attention_edges, threshold=0.5)
        assert len(high_edges["edges"]) <= len(all_edges["edges"])

    def test_with_labels(self, sample_attention_edges):
        labels = {0: "User 1", 1: "Movie A", 2: "User 2"}
        result = attention_to_json(sample_attention_edges, node_labels=labels)
        for node in result["nodes"]:
            if node["id"] in labels:
                assert node["label"] == labels[node["id"]]


class TestFormatAttentionExplanation:
    def test_empty_profiles(self):
        user = NodeAttentionProfile(node_id=0, neighbors=[], total_attention=0, top_k_neighbors=[])
        item = NodeAttentionProfile(node_id=1, neighbors=[], total_attention=0, top_k_neighbors=[])
        text = _format_attention_explanation(user, item, set(), {})
        assert "overall embedding proximity" in text

    def test_with_neighbors(self):
        user = NodeAttentionProfile(
            node_id=0,
            neighbors=[(2, 0.5), (3, 0.3)],
            total_attention=0.8,
            top_k_neighbors=[(2, 0.5), (3, 0.3)],
        )
        item = NodeAttentionProfile(
            node_id=1,
            neighbors=[(2, 0.6)],
            total_attention=0.6,
            top_k_neighbors=[(2, 0.6)],
        )
        labels = {2: "User 42", 3: "Pulp Fiction"}
        text = _format_attention_explanation(user, item, {2}, labels)
        assert "User 42" in text
        assert "Bridge" in text or "influenced" in text
