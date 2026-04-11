"""
Enhanced Graph Attention Network (GAT) for recommendation.

Improvements over the original:
- Multi-head attention (configurable number of heads)
- Residual connections between layers
- Dropout for regularization
- Layer normalization
- Attention weight extraction for explainability
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv

from backend.models.base import BaseGNN


class GATRec(BaseGNN):
    """Multi-head GAT with residual connections and attention extraction.

    Architecture:
        Embedding → GATConv₁ (multi-head) → LayerNorm → ReLU → Dropout
                  → GATConv₂ (single-head) → LayerNorm → Optional Residual

    Args:
        num_nodes: Total number of nodes (users + items).
        emb_dim: Embedding dimension for initial node features.
        hidden_dim: Hidden dimension per attention head.
        out_dim: Final output embedding dimension.
        num_heads: Number of attention heads in the first GAT layer.
        num_layers: Number of GAT layers (2 or 3).
        dropout: Dropout probability applied after each layer.
        use_residual: Whether to add skip connections between layers.
    """

    def __init__(
        self,
        num_nodes: int,
        emb_dim: int = 64,
        hidden_dim: int = 64,
        out_dim: int = 32,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
        use_residual: bool = True,
    ):
        super().__init__(num_nodes, emb_dim)
        self._out_dim = out_dim
        self.dropout = dropout
        self.use_residual = use_residual
        self.num_layers = num_layers

        # Build GAT layers
        self.gat_layers = nn.ModuleList()
        self.layer_norms = nn.ModuleList()

        # First layer: emb_dim → hidden_dim * num_heads (concatenated)
        self.gat_layers.append(
            GATConv(emb_dim, hidden_dim, heads=num_heads, dropout=dropout, concat=True)
        )
        self.layer_norms.append(nn.LayerNorm(hidden_dim * num_heads))

        # Intermediate layers (if num_layers > 2)
        for _ in range(num_layers - 2):
            self.gat_layers.append(
                GATConv(
                    hidden_dim * num_heads,
                    hidden_dim,
                    heads=num_heads,
                    dropout=dropout,
                    concat=True,
                )
            )
            self.layer_norms.append(nn.LayerNorm(hidden_dim * num_heads))

        # Final layer: hidden_dim * num_heads → out_dim (mean aggregation)
        self.gat_layers.append(
            GATConv(
                hidden_dim * num_heads,
                out_dim,
                heads=1,
                dropout=dropout,
                concat=False,
            )
        )
        self.layer_norms.append(nn.LayerNorm(out_dim))

        # Residual projection (if input/output dims mismatch)
        if use_residual:
            self.residual_proj = nn.Linear(emb_dim, out_dim, bias=False)

        # Store attention weights for explainability
        self._attention_weights: list[torch.Tensor] = []

    def forward(
        self,
        edge_index: torch.Tensor,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """Forward pass through the multi-layer GAT.

        Args:
            edge_index: Edge index tensor ``(2, num_edges)``.
            return_attention: If True, also return attention weights per layer.

        Returns:
            Node embeddings ``(num_nodes, out_dim)``.
            If return_attention=True, also returns list of
            ``(edge_index, attention_weights)`` per layer.
        """
        x = self.embedding.weight
        residual = x
        attention_data = []

        for i, (gat, norm) in enumerate(zip(self.gat_layers, self.layer_norms)):
            if return_attention:
                x, (edge_idx, attn_w) = gat(
                    x, edge_index, return_attention_weights=True
                )
                attention_data.append((edge_idx, attn_w))
            else:
                x = gat(x, edge_index)

            x = norm(x)

            # ReLU + Dropout for all but the last layer
            if i < len(self.gat_layers) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)

        # Residual connection from input embedding to output
        if self.use_residual:
            x = x + self.residual_proj(residual)

        if return_attention:
            return x, attention_data
        return x

    @property
    def output_dim(self) -> int:
        return self._out_dim
