"""Baseline recommender models for comparison."""

from backend.baselines.popularity import PopularityRecommender
from backend.baselines.matrix_factorization import MatrixFactorization
from backend.baselines.item_cf import ItemCFRecommender

__all__ = [
    "PopularityRecommender",
    "MatrixFactorization",
    "ItemCFRecommender",
]
