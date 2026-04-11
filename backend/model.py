"""
Backward-compatible model entry point.

The original ``GNNRec`` class is preserved for checkpoint loading.
New code should import from ``backend.models`` instead.
"""

import torch
from torch_geometric.nn import GATConv


class GNNRec(torch.nn.Module):
    """Original 2-layer GAT model (kept for loading legacy checkpoints).

    For new training, use ``backend.models.create_model()`` instead.
    """

    def __init__(self, num_nodes, emb_dim=32):
        super().__init__()

        self.embedding = torch.nn.Embedding(num_nodes, emb_dim)

        self.gat1 = GATConv(emb_dim, 32)
        self.gat2 = GATConv(32, 16)

    def forward(self, edge_index):
        x = self.embedding.weight
        x = self.gat1(x, edge_index).relu()
        x = self.gat2(x, edge_index)
        return x