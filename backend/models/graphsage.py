"""
GraphSAGE implementation for recommendation.

Reference:
    Hamilton et al., "Inductive Representation Learning on Large Graphs",
    NeurIPS 2017.

Key design choices:
- Sampling-based neighborhood aggregation (mean aggregator here).
- Supports inductive learning (can handle unseen nodes).
- L2 normalization of output embeddings for better retrieval.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv

from backend.models.base import BaseGNN


class GraphSAGERec(BaseGNN):
    """GraphSAGE with mean aggregation for recommendation.

    Architecture:
        Embedding → SAGEConv₁ → LayerNorm → ReLU → Dropout
                  → SAGEConv₂ → LayerNorm → L2 Normalize

    Args:
        num_nodes: Total number of nodes (users + items).
        emb_dim: Initial embedding dimension.
        hidden_dim: Hidden layer dimension.
        out_dim: Final output embedding dimension.
        num_layers: Number of SAGEConv layers.
        dropout: Dropout probability.
    """

    def __init__(
        self,
        num_nodes: int,
        emb_dim: int = 64,
        hidden_dim: int = 64,
        out_dim: int = 32,
        num_layers: int = 2,
        dropout: float = 0.1,
        **kwargs,
    ):
        super().__init__(num_nodes, emb_dim)
        self._out_dim = out_dim
        self.dropout = dropout

        self.sage_layers = nn.ModuleList()
        self.layer_norms = nn.ModuleList()

        # First layer
        self.sage_layers.append(SAGEConv(emb_dim, hidden_dim))
        self.layer_norms.append(nn.LayerNorm(hidden_dim))

        # Intermediate layers
        for _ in range(num_layers - 2):
            self.sage_layers.append(SAGEConv(hidden_dim, hidden_dim))
            self.layer_norms.append(nn.LayerNorm(hidden_dim))

        # Output layer
        self.sage_layers.append(SAGEConv(hidden_dim, out_dim))
        self.layer_norms.append(nn.LayerNorm(out_dim))

    def forward(self, edge_index: torch.Tensor) -> torch.Tensor:
        """Forward pass through GraphSAGE layers.

        Args:
            edge_index: ``(2, num_edges)`` edge tensor.

        Returns:
            L2-normalized node embeddings ``(num_nodes, out_dim)``.
        """
        x = self.embedding.weight

        for i, (sage, norm) in enumerate(zip(self.sage_layers, self.layer_norms)):
            x = sage(x, edge_index)
            x = norm(x)

            if i < len(self.sage_layers) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)

        # L2 normalization for cosine-style retrieval
        x = F.normalize(x, p=2, dim=1)
        return x

    @property
    def output_dim(self) -> int:
        return self._out_dim
