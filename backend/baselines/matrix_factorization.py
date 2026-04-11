"""
Matrix Factorization (MF) baseline for recommendation.

Implements BPR-MF (Bayesian Personalized Ranking with Matrix Factorization),
which learns latent factor vectors for users and items using the same
BPR loss as the GNN models, ensuring a fair comparison.

Reference:
    Rendle et al., "BPR: Bayesian Personalized Ranking from Implicit Feedback",
    UAI 2009.
"""

from __future__ import annotations

import logging
import random
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class _MFModule(nn.Module):
    """PyTorch module for BPR-MF."""

    def __init__(self, num_users: int, num_items: int, emb_dim: int = 64):
        super().__init__()
        self.user_emb = nn.Embedding(num_users, emb_dim)
        self.item_emb = nn.Embedding(num_items, emb_dim)
        # Bias terms
        self.user_bias = nn.Embedding(num_users, 1)
        self.item_bias = nn.Embedding(num_items, 1)

        nn.init.xavier_uniform_(self.user_emb.weight)
        nn.init.xavier_uniform_(self.item_emb.weight)
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.item_bias.weight)

    def forward(
        self,
        user_ids: torch.Tensor,
        item_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Compute user-item dot-product scores.

        Args:
            user_ids: ``(batch_size,)`` user index tensor.
            item_ids: ``(batch_size,)`` item index tensor.

        Returns:
            ``(batch_size,)`` predicted scores.
        """
        u = self.user_emb(user_ids)
        i = self.item_emb(item_ids)
        score = (u * i).sum(dim=1)
        score = score + self.user_bias(user_ids).squeeze() + self.item_bias(item_ids).squeeze()
        return score


class MatrixFactorization:
    """BPR-MF recommender with implicit feedback.

    Args:
        emb_dim: Dimensionality of latent factors.
        epochs: Number of training epochs.
        lr: Learning rate.
        batch_size: Mini-batch size for BPR sampling.
        reg: L2 regularization weight.
        seed: Random seed for reproducibility.
    """

    def __init__(
        self,
        emb_dim: int = 64,
        epochs: int = 30,
        lr: float = 1e-3,
        batch_size: int = 1024,
        reg: float = 1e-5,
        seed: int = 42,
    ) -> None:
        self.emb_dim = emb_dim
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.reg = reg
        self.seed = seed
        self._name = "MF-BPR"

        self._model: _MFModule | None = None
        self._user_map: dict[int, int] = {}
        self._item_map: dict[int, int] = {}
        self._rev_item_map: dict[int, int] = {}
        self._user_history: dict[int, set[int]] = {}

    @property
    def name(self) -> str:
        return self._name

    def fit(self, train_df: pd.DataFrame) -> None:
        """Train BPR-MF on implicit interactions.

        Args:
            train_df: DataFrame with ``['user_id', 'item_id']`` columns.
        """
        random.seed(self.seed)
        torch.manual_seed(self.seed)

        users = train_df["user_id"].unique()
        items = train_df["item_id"].unique()
        self._user_map = {u: i for i, u in enumerate(users)}
        self._item_map = {it: i for i, it in enumerate(items)}
        self._rev_item_map = {i: it for it, i in self._item_map.items()}

        # Build interaction sets
        user_items: dict[int, set[int]] = defaultdict(set)
        interactions = []
        for _, row in train_df.iterrows():
            u_idx = self._user_map[row["user_id"]]
            i_idx = self._item_map[row["item_id"]]
            user_items[u_idx].add(i_idx)
            interactions.append((u_idx, i_idx))

        self._user_history = {}
        for uid, group in train_df.groupby("user_id"):
            self._user_history[int(uid)] = set(group["item_id"].values)

        num_users = len(users)
        num_items = len(items)
        item_ids = list(range(num_items))

        self._model = _MFModule(num_users, num_items, self.emb_dim)
        optimizer = torch.optim.Adam(self._model.parameters(), lr=self.lr, weight_decay=self.reg)

        for epoch in range(self.epochs):
            self._model.train()
            random.shuffle(interactions)

            total_loss = 0.0
            n_batches = 0

            for start in range(0, len(interactions), self.batch_size):
                batch = interactions[start : start + self.batch_size]
                u_batch, pos_batch, neg_batch = [], [], []

                for u, pos in batch:
                    neg = random.choice(item_ids)
                    while neg in user_items[u]:
                        neg = random.choice(item_ids)
                    u_batch.append(u)
                    pos_batch.append(pos)
                    neg_batch.append(neg)

                u_t = torch.tensor(u_batch, dtype=torch.long)
                pos_t = torch.tensor(pos_batch, dtype=torch.long)
                neg_t = torch.tensor(neg_batch, dtype=torch.long)

                pos_score = self._model(u_t, pos_t)
                neg_score = self._model(u_t, neg_t)
                loss = F.softplus(-(pos_score - neg_score)).mean()

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                n_batches += 1

            if (epoch + 1) % 10 == 0 or epoch == 0:
                logger.info(
                    "MF Epoch %d/%d, Loss: %.4f",
                    epoch + 1,
                    self.epochs,
                    total_loss / max(n_batches, 1),
                )

    def recommend(self, user_id: int, k: int = 10) -> list[int]:
        """Generate top-K recommendations for a user.

        Args:
            user_id: Original user ID.
            k: Number of items to recommend.

        Returns:
            List of original item IDs ranked by predicted score.
        """
        if self._model is None:
            raise RuntimeError("Model not fitted. Call fit() first.")
        if user_id not in self._user_map:
            return []

        self._model.eval()
        u_idx = self._user_map[user_id]
        seen = self._user_history.get(user_id, set())

        with torch.no_grad():
            u_tensor = torch.tensor([u_idx] * len(self._item_map), dtype=torch.long)
            i_tensor = torch.arange(len(self._item_map), dtype=torch.long)
            scores = self._model(u_tensor, i_tensor)

        # Mask seen items
        for iid in seen:
            if iid in self._item_map:
                scores[self._item_map[iid]] = float("-inf")

        top_k_indices = scores.topk(k).indices.tolist()
        return [self._rev_item_map[idx] for idx in top_k_indices]

    def recommend_all(self, user_ids: list[int], k: int = 10) -> dict[int, list[int]]:
        """Batch recommendations for multiple users."""
        return {uid: self.recommend(uid, k) for uid in user_ids}
