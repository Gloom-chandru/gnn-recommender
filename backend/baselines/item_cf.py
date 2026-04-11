"""
Item-based Collaborative Filtering baseline.

Computes item-item cosine similarity from the user-item interaction matrix,
then recommends items most similar to the user's history.

This is a classic memory-based CF approach and serves as a strong baseline
for measuring whether learned embeddings (GNN, MF) add value.
"""

from __future__ import annotations

import logging
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)


class ItemCFRecommender:
    """Item-based collaborative filtering recommender.

    Builds an item–item similarity matrix from the interaction matrix,
    then generates personalized rankings by aggregating similarities
    to the user's positively-rated items.

    Args:
        top_n_similar: Number of similar items to keep per item
                       (for efficiency; 0 = keep all).
    """

    def __init__(self, top_n_similar: int = 50) -> None:
        self.top_n_similar = top_n_similar
        self._name = "Item-CF"
        self._sim_matrix: np.ndarray | None = None
        self._user_map: dict[int, int] = {}
        self._item_map: dict[int, int] = {}
        self._rev_item_map: dict[int, int] = {}
        self._user_history: dict[int, set[int]] = {}
        self._num_items: int = 0

    @property
    def name(self) -> str:
        return self._name

    def fit(self, train_df: pd.DataFrame) -> None:
        """Build item-item similarity matrix.

        Args:
            train_df: DataFrame with ``['user_id', 'item_id']`` columns.
        """
        users = train_df["user_id"].unique()
        items = train_df["item_id"].unique()
        self._user_map = {u: i for i, u in enumerate(users)}
        self._item_map = {it: i for i, it in enumerate(items)}
        self._rev_item_map = {i: it for it, i in self._item_map.items()}
        self._num_items = len(items)

        # Build sparse user-item matrix
        row_indices = train_df["user_id"].map(self._user_map).values
        col_indices = train_df["item_id"].map(self._item_map).values
        data = np.ones(len(train_df), dtype=np.float32)
        ui_matrix = sparse.csr_matrix(
            (data, (row_indices, col_indices)),
            shape=(len(users), len(items)),
        )

        # Compute item-item cosine similarity
        # item_matrix: (num_items, num_users) — each row is an item's user vector
        item_matrix = ui_matrix.T
        self._sim_matrix = cosine_similarity(item_matrix, dense_output=True).astype(np.float32)

        # Zero out self-similarity
        np.fill_diagonal(self._sim_matrix, 0.0)

        # Keep only top-N similar items (sparsify for efficiency)
        if self.top_n_similar > 0 and self.top_n_similar < self._num_items:
            for i in range(self._num_items):
                row = self._sim_matrix[i]
                if len(row) > self.top_n_similar:
                    threshold_idx = np.argpartition(row, -self.top_n_similar)[-self.top_n_similar:]
                    mask = np.ones(self._num_items, dtype=bool)
                    mask[threshold_idx] = False
                    self._sim_matrix[i, mask] = 0.0

        # Build user history
        self._user_history = {}
        for uid, group in train_df.groupby("user_id"):
            self._user_history[int(uid)] = set(group["item_id"].values)

        logger.info(
            "ItemCF fitted: %d users, %d items, similarity matrix density=%.4f",
            len(users),
            len(items),
            (self._sim_matrix > 0).mean(),
        )

    def recommend(self, user_id: int, k: int = 10) -> list[int]:
        """Generate top-K recommendations for a user.

        Score for candidate item j = Σ sim(j, h) for h in user_history.

        Args:
            user_id: Original user ID.
            k: Number of items to recommend.

        Returns:
            List of original item IDs ranked by aggregated similarity.
        """
        if self._sim_matrix is None:
            raise RuntimeError("Model not fitted. Call fit() first.")
        if user_id not in self._user_map:
            return []

        seen = self._user_history.get(user_id, set())
        seen_indices = [self._item_map[iid] for iid in seen if iid in self._item_map]

        if not seen_indices:
            return []

        # Aggregate similarity scores
        scores = self._sim_matrix[seen_indices].sum(axis=0)

        # Mask already-seen items
        for idx in seen_indices:
            scores[idx] = -np.inf

        top_k_indices = np.argpartition(scores, -k)[-k:]
        top_k_indices = top_k_indices[np.argsort(scores[top_k_indices])[::-1]]

        return [self._rev_item_map[idx] for idx in top_k_indices if scores[idx] > -np.inf]

    def recommend_all(self, user_ids: list[int], k: int = 10) -> dict[int, list[int]]:
        """Batch recommendations for multiple users."""
        return {uid: self.recommend(uid, k) for uid in user_ids}
