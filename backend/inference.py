"""
CLI / notebook helpers. Prefer the FastAPI service for production (single load).
"""

from backend.service import RecommenderService, get_recommender, init_recommender


def get_recommendations(user_id: int, k: int = 10):
    """Returns (item_id, title, score) tuples for backward compatibility."""
    try:
        svc = get_recommender()
    except RuntimeError:
        svc = init_recommender()
    rows = svc.recommend(user_id, k=k)
    return [(i, t, s) for i, t, s, _ in rows]
