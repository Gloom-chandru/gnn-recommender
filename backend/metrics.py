"""
Ranking-based evaluation metrics for recommendation systems.

Implements:
- Precision@K
- Recall@K
- NDCG@K (Normalized Discounted Cumulative Gain)
- Hit Rate@K
- MRR (Mean Reciprocal Rank)
- MAP@K (Mean Average Precision)
- Coverage (catalog coverage of recommendations)

All metrics accept a list of (predicted_ranking, ground_truth_set) pairs
and return micro-averaged scores for fair comparison across models.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class RankingMetrics:
    """Holds computed metrics for a single K value."""

    k: int
    precision: float = 0.0
    recall: float = 0.0
    ndcg: float = 0.0
    hit_rate: float = 0.0
    mrr: float = 0.0
    map_score: float = 0.0
    coverage: float = 0.0
    num_users: int = 0

    def to_dict(self) -> dict[str, float]:
        return {
            f"Precision@{self.k}": round(self.precision, 4),
            f"Recall@{self.k}": round(self.recall, 4),
            f"NDCG@{self.k}": round(self.ndcg, 4),
            f"HitRate@{self.k}": round(self.hit_rate, 4),
            f"MRR@{self.k}": round(self.mrr, 4),
            f"MAP@{self.k}": round(self.map_score, 4),
            f"Coverage@{self.k}": round(self.coverage, 4),
        }

    def __repr__(self) -> str:
        parts = [f"{k}={v}" for k, v in self.to_dict().items()]
        return f"RankingMetrics({', '.join(parts)})"


def precision_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    """Fraction of top-K items that are relevant."""
    top_k = recommended[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for item in top_k if item in relevant)
    return hits / k


def recall_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    """Fraction of relevant items captured in top-K."""
    if not relevant:
        return 0.0
    top_k = recommended[:k]
    hits = sum(1 for item in top_k if item in relevant)
    return hits / len(relevant)


def ndcg_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    """
    Normalized Discounted Cumulative Gain at K.

    DCG = Σ rel_i / log2(i + 2)  for i in [0, k)
    IDCG = best possible DCG with |relevant| hits
    """
    top_k = recommended[:k]
    if not top_k or not relevant:
        return 0.0

    # Compute DCG
    dcg = 0.0
    for i, item in enumerate(top_k):
        if item in relevant:
            dcg += 1.0 / np.log2(i + 2)  # i+2 because rank is 1-indexed

    # Compute IDCG (ideal ranking puts all relevant items first)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(ideal_hits))

    return dcg / idcg if idcg > 0 else 0.0


def hit_rate_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    """1 if any relevant item appears in top-K, else 0."""
    top_k = recommended[:k]
    return 1.0 if any(item in relevant for item in top_k) else 0.0


def reciprocal_rank(recommended: list[int], relevant: set[int], k: int) -> float:
    """Reciprocal of the rank of the first relevant item in top-K."""
    for i, item in enumerate(recommended[:k]):
        if item in relevant:
            return 1.0 / (i + 1)
    return 0.0


def average_precision_at_k(recommended: list[int], relevant: set[int], k: int) -> float:
    """
    Average Precision at K: average of Precision@i for each rank i
    where a relevant item is found.
    """
    top_k = recommended[:k]
    if not relevant or not top_k:
        return 0.0

    hits = 0
    sum_precision = 0.0
    for i, item in enumerate(top_k):
        if item in relevant:
            hits += 1
            sum_precision += hits / (i + 1)

    return sum_precision / min(len(relevant), k)


def evaluate_ranking(
    user_predictions: dict[int, list[int]],
    user_ground_truth: dict[int, set[int]],
    k_values: list[int] | None = None,
    total_items: int | None = None,
) -> list[RankingMetrics]:
    """
    Evaluate ranking quality across all users for multiple K values.

    Args:
        user_predictions: {user_id: [ranked list of item_ids]}
        user_ground_truth: {user_id: {set of relevant item_ids}}
        k_values: list of K values to evaluate (default: [5, 10, 20])
        total_items: total number of items in the catalog (for coverage)

    Returns:
        List of RankingMetrics, one per K value.
    """
    if k_values is None:
        k_values = [5, 10, 20]

    results = []
    users = sorted(set(user_predictions.keys()) & set(user_ground_truth.keys()))

    if not users:
        logger.warning("No overlapping users between predictions and ground truth")
        return [RankingMetrics(k=k) for k in k_values]

    for k in k_values:
        precisions, recalls, ndcgs = [], [], []
        hits, mrrs, aps = [], [], []
        all_recommended: set[int] = set()

        for uid in users:
            pred = user_predictions[uid]
            truth = user_ground_truth[uid]
            if not truth:
                continue

            precisions.append(precision_at_k(pred, truth, k))
            recalls.append(recall_at_k(pred, truth, k))
            ndcgs.append(ndcg_at_k(pred, truth, k))
            hits.append(hit_rate_at_k(pred, truth, k))
            mrrs.append(reciprocal_rank(pred, truth, k))
            aps.append(average_precision_at_k(pred, truth, k))
            all_recommended.update(pred[:k])

        n = len(precisions)
        coverage = len(all_recommended) / total_items if total_items else 0.0

        metrics = RankingMetrics(
            k=k,
            precision=np.mean(precisions) if precisions else 0.0,
            recall=np.mean(recalls) if recalls else 0.0,
            ndcg=np.mean(ndcgs) if ndcgs else 0.0,
            hit_rate=np.mean(hits) if hits else 0.0,
            mrr=np.mean(mrrs) if mrrs else 0.0,
            map_score=np.mean(aps) if aps else 0.0,
            coverage=coverage,
            num_users=n,
        )
        results.append(metrics)
        logger.info("  %s", metrics)

    return results
