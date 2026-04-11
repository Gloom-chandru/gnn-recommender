"""
Cold start solutions for new users and new items.

Strategies:
1. **Content-based features**: Use movie genre vectors and text embeddings
   to generate initial recommendations for new items without interactions.
2. **Popular-item fallback**: Recommend popular items to new users.
3. **Hybrid warm-up**: Blend content-based and collaborative signals
   for users/items with few interactions.

Integration with the GNN:
- New items get a content-based embedding projected into the GAT embedding space.
- New users get recommendations from a weighted blend of popularity + content matching.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from backend.config import settings
from backend.graph_builder import GENRE_COLUMNS

logger = logging.getLogger(__name__)


class ContentFeatureEncoder:
    """Encodes movie metadata (genres) into feature vectors.

    The encoder creates multi-hot genre vectors for items and
    optionally projects them into the GNN embedding space using
    a learned linear projection.

    Attributes:
        genre_dim: Number of genre categories.
    """

    def __init__(self) -> None:
        self.genre_dim = len(GENRE_COLUMNS)
        self._genre_vectors: dict[int, np.ndarray] = {}
        self._projection: nn.Linear | None = None

    def fit(
        self,
        item_genres: dict[int, list[str]],
        gnn_embeddings: Optional[torch.Tensor] = None,
        item_map: Optional[dict[int, int]] = None,
    ) -> None:
        """Build genre vectors and optionally learn a projection to GNN space.

        Args:
            item_genres: Dict of item_id -> list of genre strings.
            gnn_embeddings: Pre-computed GNN embeddings (for projection learning).
            item_map: item_id -> node_index mapping.
        """
        # Build multi-hot genre vectors
        for iid, genres in item_genres.items():
            vec = np.zeros(self.genre_dim, dtype=np.float32)
            for g in genres:
                if g in GENRE_COLUMNS:
                    idx = GENRE_COLUMNS.index(g)
                    vec[idx] = 1.0
            # L2 normalize
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec /= norm
            self._genre_vectors[iid] = vec

        # Learn projection from genre space to GNN embedding space
        if gnn_embeddings is not None and item_map is not None:
            self._learn_projection(gnn_embeddings, item_map)

        logger.info("ContentFeatureEncoder fitted for %d items", len(self._genre_vectors))

    def _learn_projection(
        self,
        gnn_embeddings: torch.Tensor,
        item_map: dict[int, int],
    ) -> None:
        """Learn a linear projection from genre vectors to GNN embedding space.

        Minimizes MSE between projected genre vectors and actual GNN embeddings
        for items that exist in both spaces.
        """
        # Collect paired data
        genre_vecs = []
        gnn_vecs = []
        for iid, g_vec in self._genre_vectors.items():
            if iid in item_map:
                genre_vecs.append(g_vec)
                gnn_vecs.append(gnn_embeddings[item_map[iid]].detach().cpu().numpy())

        if len(genre_vecs) < 10:
            logger.warning("Too few items for projection learning (%d)", len(genre_vecs))
            return

        X = torch.tensor(np.array(genre_vecs), dtype=torch.float32)
        Y = torch.tensor(np.array(gnn_vecs), dtype=torch.float32)

        emb_dim = Y.shape[1]
        self._projection = nn.Linear(self.genre_dim, emb_dim, bias=True)

        optimizer = torch.optim.Adam(self._projection.parameters(), lr=1e-3)
        for epoch in range(200):
            pred = self._projection(X)
            loss = nn.functional.mse_loss(pred, Y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        logger.info("Projection learned: genre(%d) -> emb(%d), final MSE=%.4f",
                     self.genre_dim, emb_dim, loss.item())

    def get_content_embedding(self, item_id: int) -> Optional[torch.Tensor]:
        """Get a content-based embedding for an item.

        If a projection is available, returns the projected genre vector.
        Otherwise returns the raw multi-hot genre vector.

        Args:
            item_id: The item to embed.

        Returns:
            Tensor embedding or None if item has no genre data.
        """
        if item_id not in self._genre_vectors:
            return None

        genre_vec = torch.tensor(self._genre_vectors[item_id], dtype=torch.float32)

        if self._projection is not None:
            self._projection.eval()
            with torch.no_grad():
                return self._projection(genre_vec.unsqueeze(0)).squeeze(0)

        return genre_vec

    def get_genre_similarity(self, item_a: int, item_b: int) -> float:
        """Compute cosine similarity between two items' genre vectors.

        Args:
            item_a: First item ID.
            item_b: Second item ID.

        Returns:
            Cosine similarity (0 to 1).
        """
        va = self._genre_vectors.get(item_a)
        vb = self._genre_vectors.get(item_b)
        if va is None or vb is None:
            return 0.0
        dot = float(np.dot(va, vb))
        return dot  # Already L2-normalized


class ColdStartHandler:
    """Handles recommendations for new users and new items.

    Strategy for new users:
        1. Return popular items filtered by any known preferences.
        2. If user provides genre preferences, use content matching.

    Strategy for new items:
        1. Project content features into embedding space.
        2. Use FAISS to find similar items by projected embedding.
    """

    def __init__(
        self,
        content_encoder: ContentFeatureEncoder,
        popularity_ranking: list[tuple[int, int]],
        item_genres: dict[int, list[str]],
    ) -> None:
        self.content_encoder = content_encoder
        self.popularity_ranking = popularity_ranking
        self.item_genres = item_genres

    def recommend_for_new_user(
        self,
        preferred_genres: list[str] | None = None,
        k: int = 10,
        exclude_items: set[int] | None = None,
    ) -> list[tuple[int, str]]:
        """Recommend items for a user with no interaction history.

        Args:
            preferred_genres: Optional list of preferred genre strings.
            k: Number of recommendations.
            exclude_items: Items to exclude from results.

        Returns:
            List of (item_id, reason) tuples.
        """
        exclude = exclude_items or set()

        if not preferred_genres:
            # Pure popularity fallback
            results = []
            for iid, count in self.popularity_ranking:
                if iid not in exclude:
                    results.append((
                        iid,
                        f"Popular choice ({count} interactions in training data).",
                    ))
                if len(results) >= k:
                    break
            return results

        # Genre-weighted popularity
        preferred = set(g.lower() for g in preferred_genres)
        scored: list[tuple[int, float, int]] = []

        for iid, count in self.popularity_ranking:
            if iid in exclude:
                continue
            genres = self.item_genres.get(iid, [])
            overlap = len(set(g.lower() for g in genres) & preferred)
            # Score = genre_overlap * log(popularity + 1)
            score = overlap * np.log1p(count) + 0.01 * np.log1p(count)
            scored.append((iid, score, count))

        scored.sort(key=lambda x: x[1], reverse=True)

        results = []
        for iid, score, count in scored[:k]:
            genres = self.item_genres.get(iid, [])
            matched = [g for g in genres if g.lower() in preferred]
            if matched:
                reason = (
                    f"Matches your preferred genres ({', '.join(matched)}) "
                    f"and is popular ({count} interactions)."
                )
            else:
                reason = f"Popular choice ({count} interactions)."
            results.append((iid, reason))

        return results

    def get_new_item_embedding(self, item_id: int) -> Optional[torch.Tensor]:
        """Get an embedding for a new item not in the training graph.

        Uses content features projected into the GNN embedding space.

        Args:
            item_id: The new item's ID.

        Returns:
            Projected embedding tensor, or None if no content features available.
        """
        return self.content_encoder.get_content_embedding(item_id)
