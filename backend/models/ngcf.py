"""
Neural Graph Collaborative Filtering (NGCF) for recommendation.

Reference:
    Wang et al., "Neural Graph Collaborative Filtering", SIGIR 2019.

Key design choices:
- Feature transformation AND interaction during message passing
- Bi-linear interaction term: W2 * (e_i ⊙ e_j) captures user-item affinity
- Non-linear activations (LeakyReLU) at each layer
- Message dropout for regularization
- Layer combination via concatenation (not averaging like LightGCN)

Theoretical differences from other GNN architectures:
┌──────────┬──────────────┬───────────────────┬──────────────────┐
│ Property │ GAT          │ LightGCN          │ NGCF             │
├──────────┼──────────────┼───────────────────┼──────────────────┤
│ Trans.   │ Linear + attn│ None (identity)   │ Two linear layers│
│ Non-lin  │ ReLU         │ None              │ LeakyReLU        │
│ Interact │ Attention wt │ None              │ Element-wise mult│
│ Combine  │ Last layer   │ Weighted mean     │ Concatenation    │
│ Complex  │ High         │ Very low          │ Medium-high      │
└──────────┴──────────────┴───────────────────┴──────────────────┘

NGCF captures richer interaction patterns but is more parameter-heavy
than LightGCN. In practice, LightGCN often matches or beats NGCF due
to the regularization benefit of simplicity (Occam's razor in GNNs).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import degree

from backend.models.base import BaseGNN


class NGCFLayer(nn.Module):
    """Single NGCF propagation layer with bi-linear interaction.

    Computes:
        m_{u←i} = (1/√|N_u|√|N_i|) * (W1 * e_i + W2 * (e_i ⊙ e_u))
        e_u^(l+1) = LeakyReLU(W1 * e_u + Σ m_{u←i})

    Args:
        in_dim: Input embedding dimension.
        out_dim: Output embedding dimension.
        dropout: Message dropout probability.
    """

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1):
        super().__init__()
        self.W1 = nn.Linear(in_dim, out_dim, bias=True)
        self.W2 = nn.Linear(in_dim, out_dim, bias=True)
        self.dropout = dropout
        self.leaky_relu = nn.LeakyReLU(0.2)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        norm: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass of one NGCF layer.

        Args:
            x: Node embeddings ``(num_nodes, in_dim)``.
            edge_index: ``(2, num_edges)`` COO edge tensor.
            norm: ``(num_edges,)`` precomputed normalization weights.

        Returns:
            Updated node embeddings ``(num_nodes, out_dim)``.
        """
        row, col = edge_index

        # Self-transformation
        self_msg = self.W1(x)

        # Neighbor message with bi-linear interaction
        neighbor_emb = x[col]
        self_emb_expanded = x[row]

        # W1 * e_j + W2 * (e_i ⊙ e_j)   [element-wise interaction]
        interaction = self_emb_expanded * neighbor_emb
        msg = self.W1(neighbor_emb) + self.W2(interaction)

        # Apply normalization
        msg = msg * norm.unsqueeze(-1)

        # Message dropout
        if self.dropout > 0 and self.training:
            msg = F.dropout(msg, p=self.dropout, training=True)

        # Aggregate: scatter_add
        agg = torch.zeros_like(self_msg)
        agg.scatter_add_(0, row.unsqueeze(-1).expand_as(msg), msg)

        # Combine and activate
        out = self.leaky_relu(self_msg + agg)

        return out


class NGCFRec(BaseGNN):
    """Neural Graph Collaborative Filtering model.

    Architecture:
        E⁰ = Embedding (Xavier init)
        E^(k) = LeakyReLU(W1·E^(k-1) + Σ norm*(W1·e_j + W2·(e_i⊙e_j)))
        E_final = concat(E⁰, E¹, ..., E^K)  → Final projection

    This captures higher-order user-item interaction signals through
    explicit feature interaction during message passing.

    Args:
        num_nodes: Total number of nodes (users + items).
        emb_dim: Initial embedding dimension.
        hidden_dim: Hidden layer dimension per NGCF layer.
        out_dim: Final output dimension after concatenation + projection.
        num_layers: Number of NGCF propagation layers.
        dropout: Message dropout rate.
    """

    def __init__(
        self,
        num_nodes: int,
        emb_dim: int = 64,
        hidden_dim: int = 64,
        out_dim: int = 32,
        num_layers: int = 3,
        dropout: float = 0.1,
        **kwargs,
    ):
        super().__init__(num_nodes, emb_dim)
        self._out_dim = out_dim
        self.num_layers = num_layers
        self.dropout = dropout

        # NGCF layers
        self.ngcf_layers = nn.ModuleList()

        # First layer: emb_dim → hidden_dim
        self.ngcf_layers.append(NGCFLayer(emb_dim, hidden_dim, dropout))

        # Subsequent layers: hidden_dim → hidden_dim
        for _ in range(num_layers - 1):
            self.ngcf_layers.append(NGCFLayer(hidden_dim, hidden_dim, dropout))

        # Layer normalization after each layer
        self.layer_norms = nn.ModuleList(
            [nn.LayerNorm(hidden_dim) for _ in range(num_layers)]
        )

        # Final projection from concatenated multi-scale embeddings → out_dim
        concat_dim = emb_dim + hidden_dim * num_layers
        self.final_proj = nn.Linear(concat_dim, out_dim, bias=False)

    def _compute_norm(self, edge_index: torch.Tensor) -> torch.Tensor:
        """Compute symmetric normalization: 1/√|N_u| · 1/√|N_i|."""
        row, col = edge_index
        deg = degree(col, num_nodes=self.num_nodes, dtype=torch.float)
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float("inf")] = 0.0
        return deg_inv_sqrt[row] * deg_inv_sqrt[col]

    def forward(self, edge_index: torch.Tensor) -> torch.Tensor:
        """Forward pass: K rounds of NGCF propagation + concatenation.

        Args:
            edge_index: ``(2, num_edges)`` edge tensor.

        Returns:
            Node embeddings ``(num_nodes, out_dim)``.
        """
        norm = self._compute_norm(edge_index)
        all_embs = [self.embedding.weight]

        x = self.embedding.weight
        for i, (ngcf, ln) in enumerate(zip(self.ngcf_layers, self.layer_norms)):
            x = ngcf(x, edge_index, norm)
            x = ln(x)

            # Embedding dropout
            if self.dropout > 0 and self.training:
                x = F.dropout(x, p=self.dropout, training=True)

            all_embs.append(x)

        # Concatenate all layer embeddings (multi-scale representation)
        concat = torch.cat(all_embs, dim=1)

        # Project to final dimension
        out = self.final_proj(concat)

        # L2 normalize for retrieval
        out = F.normalize(out, p=2, dim=1)

        return out

    @property
    def output_dim(self) -> int:
        return self._out_dim
