"""
LightGCN implementation for recommendation.

Reference:
    He et al., "LightGCN: Simplifying and Powering Graph Convolution
    Network for Recommendation", SIGIR 2020.

Key design choices:
- No feature transformation (no weight matrices per layer).
- No non-linear activation functions.
- Layer combination via weighted mean of all layer embeddings.
- Much faster and often more effective than full GCN for CF.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.utils import degree

from backend.models.base import BaseGNN


class LightGCNRec(BaseGNN):
    """LightGCN: linear propagation with layer-wise embedding averaging.

    Architecture:
        E⁰ = Embedding
        E^(k) = D^(-0.5) A D^(-0.5) E^(k-1)    (symmetric normalization)
        E_final = mean(E⁰, E¹, ..., E^K)

    Args:
        num_nodes: Total number of nodes (users + items).
        emb_dim: Embedding dimension (also the output dim).
        num_layers: Number of LGC propagation layers.
        dropout: Dropout on propagated embeddings.
    """

    def __init__(
        self,
        num_nodes: int,
        emb_dim: int = 64,
        num_layers: int = 3,
        dropout: float = 0.0,
        **kwargs,
    ):
        super().__init__(num_nodes, emb_dim)
        self.num_layers = num_layers
        self.dropout = dropout
        # Learnable layer combination weights (optional; default = uniform)
        self.alpha = nn.Parameter(torch.ones(num_layers + 1) / (num_layers + 1))

    def _compute_norm(self, edge_index: torch.Tensor) -> torch.Tensor:
        """Compute symmetric normalization coefficients D^(-0.5) for each edge.

        Args:
            edge_index: ``(2, num_edges)`` COO edge tensor.

        Returns:
            ``(num_edges,)`` normalization weights.
        """
        row, col = edge_index
        deg = degree(col, num_nodes=self.num_nodes, dtype=torch.float)
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float("inf")] = 0.0
        return deg_inv_sqrt[row] * deg_inv_sqrt[col]

    def forward(self, edge_index: torch.Tensor) -> torch.Tensor:
        """Forward pass: K rounds of normalized propagation + layer averaging.

        Args:
            edge_index: ``(2, num_edges)`` edge tensor.

        Returns:
            Node embeddings ``(num_nodes, emb_dim)``.
        """
        norm = self._compute_norm(edge_index)
        all_embs = [self.embedding.weight]

        x = self.embedding.weight
        for _ in range(self.num_layers):
            # Sparse message passing: x' = Ã x  (via scatter)
            row, col = edge_index
            msg = x[col] * norm.unsqueeze(-1)
            x = torch.zeros_like(x)
            x.scatter_add_(0, row.unsqueeze(-1).expand_as(msg), msg)

            if self.dropout > 0 and self.training:
                x = torch.nn.functional.dropout(x, p=self.dropout)

            all_embs.append(x)

        # Weighted layer combination
        weights = torch.softmax(self.alpha, dim=0)
        out = sum(w * e for w, e in zip(weights, all_embs))

        return out

    @property
    def output_dim(self) -> int:
        return self.emb_dim
