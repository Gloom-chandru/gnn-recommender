"""
Recommendation explainability module.

Provides multiple explanation strategies:
1. **Embedding bridge**: Shows which of the user's rated items are closest
   to the recommended item in embedding space.
2. **Attention-based**: Shows which graph neighbors had highest attention
   weights during message passing (GAT models only).
3. **Co-rater analysis**: Shows how many users rated both the recommended
   item and the user's favorites.
4. **Genre overlap**: Explains via shared genres between the user's
   history and the recommended item.

Use ``RecommenderService.explain_recommendation`` for the combined
explanation, or call individual functions for specific aspects.
"""

from __future__ import annotations


def explain_recommendation(user_id: int, item_id: int, lang: str = "en") -> str:
    """Generate a combined explanation for a recommendation.

    Delegates to the loaded RecommenderService which has access to
    embeddings, graph structure, and attention weights.

    Args:
        user_id: The user receiving the recommendation.
        item_id: The recommended item.
        lang: Language code ('en', 'ta', 'both').

    Returns:
        Human-readable explanation string.
    """
    try:
        from backend.service import get_recommender

        return get_recommender().explain_recommendation(user_id, item_id, lang=lang)
    except RuntimeError:
        return (
            "Explanation needs a loaded model. Start the API or call "
            "RecommenderService.explain_recommendation from an initialized service."
        )


def explain(user_id, item_id):
    """Backward-compatible alias for explain_recommendation."""
    return explain_recommendation(user_id, item_id)


def explain_attention(user_id: int, item_id: int) -> dict | None:
    """Get attention-based explanation data.

    Only available when using GAT models that support attention extraction.

    Args:
        user_id: The user ID.
        item_id: The recommended item ID.

    Returns:
        Dict with attention weight data, or None if not available.
    """
    try:
        from backend.service import get_recommender
        from backend.attention_extractor import (
            extract_attention_weights,
            explain_with_attention,
        )

        svc = get_recommender()
        if not svc.loaded or svc._embeddings is None:
            return None

        # Only GAT models support attention extraction
        if not hasattr(svc, "_model") or svc._model is None:
            return None

        user_node = svc._user_map.get(user_id)
        item_node = svc._item_map.get(item_id)
        if user_node is None or item_node is None:
            return None

        # Build node labels for human-readable output
        node_labels: dict[int, str] = {}
        for uid, idx in svc._user_map.items():
            node_labels[idx] = f"User {uid}"
        for iid, idx in svc._item_map.items():
            title = svc._titles_en.get(iid, f"Item {iid}")
            node_labels[idx] = title

        attention_edges = extract_attention_weights(svc._model, svc._edge_index)
        return explain_with_attention(
            attention_edges,
            user_node,
            item_node,
            node_labels=node_labels,
            top_k=3,
        )
    except (RuntimeError, TypeError, ImportError):
        return None
