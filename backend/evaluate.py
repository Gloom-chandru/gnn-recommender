import torch
from collections import defaultdict
from sklearn.model_selection import train_test_split

from backend.config import settings
from backend.model import GNNRec
from backend.graph_builder import build_graph


def evaluate():
    num_nodes, edge_index, user_map, item_map, df = build_graph()

    _, test_df = train_test_split(df, test_size=0.2, random_state=42)

    model = GNNRec(num_nodes)
    try:
        state = torch.load(settings.model_path, map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(settings.model_path, map_location="cpu")
    model.load_state_dict(state)
    model.eval()

    with torch.no_grad():
        embeddings = model(edge_index)

    user_test = defaultdict(set)

    for _, row in test_df.iterrows():
        u = user_map[row["user_id"]]
        i = item_map[row["item_id"]]
        user_test[u].add(i)

    # Vectorized scoring: precompute all item embeddings as a matrix
    item_indices = torch.tensor(sorted(item_map.values()), dtype=torch.long)
    item_emb_matrix = embeddings[item_indices]  # (num_items, dim)

    precision, recall = [], []

    for u in user_test:
        user_emb = embeddings[u].unsqueeze(0)  # (1, dim)
        scores = (user_emb @ item_emb_matrix.T).squeeze(0)  # (num_items,)
        top_k_idx = scores.topk(10).indices
        top_k = set(item_indices[top_k_idx].tolist())

        hits = len(top_k & user_test[u])

        precision.append(hits / 10)
        recall.append(hits / len(user_test[u]))

    print(f"Precision@10: {sum(precision)/len(precision):.4f}")
    print(f"Recall@10: {sum(recall)/len(recall):.4f}")


if __name__ == "__main__":
    evaluate()
