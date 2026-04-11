def explain_recommendation(user_id: int, item_id: int) -> str:
    """Short, user-facing explanation (graph + collaborative signal)."""
    _ = user_id
    return (
        f"Movie {item_id} ranks highly because users with a similar interaction "
        "pattern on the bipartite user–movie graph also engaged with it "
        "(GNN propagation + similarity retrieval)."
    )


def explain(user_id, item_id):
    """Backward-compatible alias."""
    return explain_recommendation(user_id, item_id)
