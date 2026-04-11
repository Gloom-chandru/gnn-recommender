def explain_recommendation(user_id: int, item_id: int, lang: str = "en") -> str:
    """Use RecommenderService.explain_recommendation when the API is loaded."""
    try:
        from backend.service import get_recommender

        return get_recommender().explain_recommendation(user_id, item_id, lang=lang)
    except RuntimeError:
        return (
            "Explanation needs a loaded model. Start the API or call "
            "RecommenderService.explain_recommendation from an initialized service."
        )


def explain(user_id, item_id):
    return explain_recommendation(user_id, item_id)
