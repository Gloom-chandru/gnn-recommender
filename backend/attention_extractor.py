"""
Attention weight extraction and visualization for GAT explainability.

Provides tools to:
- Extract per-edge attention weights from trained GAT models
- Identify the most influential neighbors for each recommendation
- Generate human-readable attention-based explanations
- Export attention data for visualization
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass

import torch
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class AttentionEdge:
    """A single edge with its attention weight."""

    source_node: int
    target_node: int
    weight: float
    layer: int


@dataclass
class NodeAttentionProfile:
    """Attention profile for a single node (user or item)."""

    node_id: int
    neighbors: list[tuple[int, float]]  # (neighbor_id, attention_weight)
    total_attention: float
    top_k_neighbors: list[tuple[int, float]]


def extract_attention_weights(
    model,
    edge_index: torch.Tensor,
) -> list[list[AttentionEdge]]:
    """Extract attention weights from all GAT layers.

    Only works with models that support ``return_attention=True``
    in their forward method (i.e., GATRec from backend.models.gat).

    Args:
        model: A trained GAT model with attention extraction support.
        edge_index: The graph's edge index tensor.

    Returns:
        List of lists: one inner list per layer, each containing
        AttentionEdge objects for all edges.

    Raises:
        TypeError: If the model doesn't support attention extraction.
    """
    model.eval()

    if not hasattr(model, "forward"):
        raise TypeError("Model must have a forward() method")

    try:
        with torch.no_grad():
            _, attention_data = model(edge_index, return_attention=True)
    except TypeError:
        raise TypeError(
            "This model doesn't support attention extraction. "
            "Use GATRec from backend.models.gat."
        )

    all_edges: list[list[AttentionEdge]] = []
    for layer_idx, (edge_idx, attn_weights) in enumerate(attention_data):
        layer_edges = []
        # attn_weights shape: (num_edges, num_heads) or (num_edges, 1)
        if attn_weights.dim() == 2:
            # Average across attention heads
            avg_weights = attn_weights.mean(dim=1)
        else:
            avg_weights = attn_weights

        for i in range(edge_idx.size(1)):
            src = int(edge_idx[0, i])
            tgt = int(edge_idx[1, i])
            w = float(avg_weights[i])
            layer_edges.append(AttentionEdge(src, tgt, w, layer_idx))

        all_edges.append(layer_edges)

    return all_edges


def get_node_attention_profile(
    attention_edges: list[list[AttentionEdge]],
    node_idx: int,
    top_k: int = 5,
    layer: int = -1,
) -> NodeAttentionProfile:
    """Build the attention profile for a specific node.

    Aggregates incoming attention weights to show which neighbors
    the model attended to most when computing this node's embedding.

    Args:
        attention_edges: Output from extract_attention_weights().
        node_idx: The node index to profile.
        top_k: Number of top neighbors to highlight.
        layer: Which layer to use (-1 = last layer).

    Returns:
        NodeAttentionProfile with neighbor attention breakdown.
    """
    target_layer = attention_edges[layer]

    # Collect incoming edges (neighbor -> node)
    neighbor_weights: dict[int, float] = defaultdict(float)
    for edge in target_layer:
        if edge.target_node == node_idx:
            neighbor_weights[edge.source_node] += edge.weight

    # Sort by attention weight
    sorted_neighbors = sorted(
        neighbor_weights.items(), key=lambda x: x[1], reverse=True
    )

    total = sum(w for _, w in sorted_neighbors)

    return NodeAttentionProfile(
        node_id=node_idx,
        neighbors=sorted_neighbors,
        total_attention=total,
        top_k_neighbors=sorted_neighbors[:top_k],
    )


def explain_with_attention(
    attention_edges: list[list[AttentionEdge]],
    user_node_idx: int,
    item_node_idx: int,
    node_labels: dict[int, str] | None = None,
    top_k: int = 3,
) -> dict:
    """Generate an attention-based explanation for a recommendation.

    Shows which nodes (users/items) had the most attention influence
    on both the user's and item's final embeddings.

    Args:
        attention_edges: Output from extract_attention_weights().
        user_node_idx: Node index of the user in the graph.
        item_node_idx: Node index of the recommended item.
        node_labels: Optional mapping from node index to human-readable label.
        top_k: Number of top attention neighbors to include.

    Returns:
        Dict with structured explanation data.
    """
    labels = node_labels or {}

    user_profile = get_node_attention_profile(
        attention_edges, user_node_idx, top_k=top_k
    )
    item_profile = get_node_attention_profile(
        attention_edges, item_node_idx, top_k=top_k
    )

    # Find shared high-attention neighbors (connecting paths)
    user_neighbors = set(n for n, _ in user_profile.top_k_neighbors)
    item_neighbors = set(n for n, _ in item_profile.top_k_neighbors)
    shared = user_neighbors & item_neighbors

    explanation = {
        "user_node": user_node_idx,
        "item_node": item_node_idx,
        "user_top_neighbors": [
            {
                "node": n,
                "label": labels.get(n, f"node_{n}"),
                "attention_weight": round(w, 4),
            }
            for n, w in user_profile.top_k_neighbors
        ],
        "item_top_neighbors": [
            {
                "node": n,
                "label": labels.get(n, f"node_{n}"),
                "attention_weight": round(w, 4),
            }
            for n, w in item_profile.top_k_neighbors
        ],
        "shared_neighbors": [
            {"node": n, "label": labels.get(n, f"node_{n}")}
            for n in shared
        ],
        "explanation_text": _format_attention_explanation(
            user_profile, item_profile, shared, labels
        ),
    }

    return explanation


def _format_attention_explanation(
    user_profile: NodeAttentionProfile,
    item_profile: NodeAttentionProfile,
    shared_neighbors: set[int],
    labels: dict[int, str],
) -> str:
    """Generate a human-readable explanation from attention data."""
    parts = []

    # User attention summary
    if user_profile.top_k_neighbors:
        top_user_items = []
        for n, w in user_profile.top_k_neighbors[:3]:
            label = labels.get(n, f"node {n}")
            top_user_items.append(f"*{label}* (attn: {w:.3f})")
        parts.append(
            f"Your profile embedding was most influenced by: {', '.join(top_user_items)}."
        )

    # Item attention summary
    if item_profile.top_k_neighbors:
        top_item_neighbors = []
        for n, w in item_profile.top_k_neighbors[:3]:
            label = labels.get(n, f"node {n}")
            top_item_neighbors.append(f"*{label}* (attn: {w:.3f})")
        parts.append(
            f"This movie's representation was shaped by: {', '.join(top_item_neighbors)}."
        )

    # Shared path explanation
    if shared_neighbors:
        shared_labels = [labels.get(n, f"node {n}") for n in shared_neighbors]
        parts.append(
            f"**Bridge connections**: {', '.join(shared_labels)} "
            f"influenced both your profile and this movie."
        )

    if not parts:
        parts.append(
            "Recommended based on overall embedding proximity in the "
            "graph attention network."
        )

    return " ".join(parts)


def attention_to_json(
    attention_edges: list[list[AttentionEdge]],
    node_labels: dict[int, str] | None = None,
    threshold: float = 0.01,
) -> dict:
    """Export attention weights to a JSON-serializable format for visualization.

    Filters edges below the threshold to reduce noise.

    Args:
        attention_edges: Output from extract_attention_weights().
        node_labels: Optional node label mapping.
        threshold: Minimum attention weight to include.

    Returns:
        Dict with nodes and edges arrays suitable for d3/vis.js.
    """
    labels = node_labels or {}
    nodes_set: set[int] = set()
    edges_list = []

    for layer_edges in attention_edges:
        for edge in layer_edges:
            if edge.weight >= threshold:
                nodes_set.add(edge.source_node)
                nodes_set.add(edge.target_node)
                edges_list.append({
                    "source": edge.source_node,
                    "target": edge.target_node,
                    "weight": round(edge.weight, 4),
                    "layer": edge.layer,
                })

    nodes_list = [
        {"id": n, "label": labels.get(n, f"node_{n}")}
        for n in sorted(nodes_set)
    ]

    return {"nodes": nodes_list, "edges": edges_list}
