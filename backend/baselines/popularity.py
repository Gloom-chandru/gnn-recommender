"""
Popularity-based baseline recommender.

Recommends items sorted by interaction count (most popular first).
This is the simplest non-personalized baseline, yet surprisingly
competitive on cold-start users or sparse datasets.
"""

from __future__ import annotations

import logging
from collections import Counter

import pandas as pd

logger = logging.getLogger(__name__)


class PopularityRecommender:
    """Non-personalized popularity recommender.

    Ranks items by global interaction count, optionally filtering
    out items the user has already interacted with.

    Attributes:
        item_popularity: Sorted list of ``(item_id, count)`` pairs.
    """

    def __init__(self) -> None:
        self.item_popularity: list[tuple[int, int]] = []
        self._user_history: dict[int, set[int]] = {}
        self._name = "Popularity"

    @property
    def name(self) -> str:
        return self._name

    def fit(self, train_df: pd.DataFrame) -> None:
        """Build popularity ranking from training interactions.

        Args:
            train_df: DataFrame with columns ``['user_id', 'item_id']``.
        """
        counts = Counter(train_df["item_id"].values)
        self.item_popularity = counts.most_common()

        # Build user history for filtering
        self._user_history = {}
        for uid, group in train_df.groupby("user_id"):
            self._user_history[int(uid)] = set(group["item_id"].values)

        logger.info(
            "PopularityRecommender fitted: %d items, most popular has %d interactions",
            len(self.item_popularity),
            self.item_popularity[0][1] if self.item_popularity else 0,
        )

    def recommend(self, user_id: int, k: int = 10) -> list[int]:
        """Return top-K items the user hasn't seen, ranked by popularity.

        Args:
            user_id: The user to generate recommendations for.
            k: Number of recommendations.

        Returns:
            List of item IDs sorted by descending popularity.
        """
        seen = self._user_history.get(user_id, set())
        out = []
        for item_id, _ in self.item_popularity:
            if item_id not in seen:
                out.append(item_id)
            if len(out) >= k:
                break
        return out

    def recommend_all(self, user_ids: list[int], k: int = 10) -> dict[int, list[int]]:
        """Generate recommendations for a batch of users.

        Args:
            user_ids: List of user IDs.
            k: Number of recommendations per user.

        Returns:
            Dict mapping user_id → ranked item list.
        """
        return {uid: self.recommend(uid, k) for uid in user_ids}
