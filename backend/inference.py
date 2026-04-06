import torch
import pandas as pd
import os

from backend.model import GNNRec
from backend.graph_builder import build_graph
from backend.faiss_index import FaissIndex

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "saved_model.pt")
ITEM_PATH = os.path.join(BASE_DIR, "data", "ml-100k", "u.item")


def get_movie_titles():
    df = pd.read_csv(ITEM_PATH, sep="|", encoding="latin-1", header=None)
    df.columns = ["item_id", "title"] + [f"col{i}" for i in range(22)]
    return dict(zip(df["item_id"], df["title"]))


def get_recommendations(user_id, k=10):
    x, edge_index, user_map, item_map, df = build_graph()

    if user_id not in user_map:
        raise ValueError("Invalid user_id")

    num_nodes = x.shape[0]
    model = GNNRec(num_nodes)
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()

    movie_titles = get_movie_titles()

    with torch.no_grad():
        embeddings = model(edge_index)

    user_idx = user_map[user_id]
    user_emb = embeddings[user_idx]

    seen_items = set(df[df["user_id"] == user_id]["item_id"].values)

    # 🔥 FAISS INDEX
    index = FaissIndex(embeddings.shape[1])
    index.build(embeddings)

    scores, indices = index.search(user_emb, k=200)

    # 🔥 FIX: reverse mapping
    index_to_item = {v: k for k, v in item_map.items()}

    results = []

    for idx, score in zip(indices, scores):
        # Skip user nodes
        if idx < len(user_map):
            continue

        item_id = index_to_item.get(idx)

        if item_id is None:
            continue

        # Skip already seen
        if item_id in seen_items:
            continue

        results.append(
            (item_id, movie_titles.get(item_id, "Unknown"), float(score))
        )

        if len(results) >= k:
            return results

    return results