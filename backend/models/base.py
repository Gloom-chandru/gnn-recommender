"""
Base GNN class defining the interface all recommendation models share.
"""

from abc import ABC, abstractmethod

import torch
import torch.nn as nn


class BaseGNN(nn.Module, ABC):
    """Abstract base class for GNN-based recommender models.

    Every subclass must implement ``forward(edge_index) -> Tensor``
    returning node embeddings of shape ``(num_nodes, output_dim)``.
    """

    def __init__(self, num_nodes: int, emb_dim: int = 64):
        super().__init__()
        self.num_nodes = num_nodes
        self.emb_dim = emb_dim
        self.embedding = nn.Embedding(num_nodes, emb_dim)
        nn.init.xavier_uniform_(self.embedding.weight)

    @abstractmethod
    def forward(self, edge_index: torch.Tensor) -> torch.Tensor:
        """Run the GNN forward pass and return node embeddings.

        Args:
            edge_index: COO format edge index of shape ``(2, num_edges)``.

        Returns:
            Tensor of shape ``(num_nodes, output_dim)``.
        """
        ...

    def bpr_loss(
        self,
        user_emb: torch.Tensor,
        pos_emb: torch.Tensor,
        neg_emb: torch.Tensor,
        reg_weight: float = 1e-5,
    ) -> torch.Tensor:
        """Bayesian Personalized Ranking loss with L2 regularization.

        Uses the numerically-stable ``softplus(-(pos - neg))`` formulation.

        Args:
            user_emb: User embeddings ``(batch_size, dim)``.
            pos_emb: Positive item embeddings ``(batch_size, dim)``.
            neg_emb: Negative item embeddings ``(batch_size, dim)``.
            reg_weight: L2 regularization coefficient.

        Returns:
            Scalar BPR loss tensor.
        """
        pos_score = (user_emb * pos_emb).sum(dim=1)
        neg_score = (user_emb * neg_emb).sum(dim=1)
        bpr = torch.nn.functional.softplus(-(pos_score - neg_score)).mean()

        # L2 regularization on embeddings
        reg = reg_weight * (
            user_emb.norm(2).pow(2)
            + pos_emb.norm(2).pow(2)
            + neg_emb.norm(2).pow(2)
        ) / user_emb.shape[0]

        return bpr + reg

    @property
    def output_dim(self) -> int:
        """Output embedding dimensionality (determined after first forward)."""
        # Subclasses may override this to return a static value
        return self.emb_dim
