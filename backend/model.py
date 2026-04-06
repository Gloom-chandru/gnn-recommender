import torch
from torch_geometric.nn import GATConv


class GNNRec(torch.nn.Module):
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