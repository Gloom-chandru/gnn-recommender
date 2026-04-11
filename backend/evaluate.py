import torch
from collections import defaultdict
from sklearn.model_selection import train_test_split

from backend.config import settings
from backend.model import GNNRec
from backend.graph_builder import build_graph


def evaluate():
    x, edge_index, user_map, item_map, df = build_graph()

    _, test_df = train_test_split(df, test_size=0.2, random_state=42)

    num_nodes = x.shape[0]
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

    precision, recall = [], []

    for u in user_test:
        user_emb = embeddings[u]

        scores = []
        for i in item_map.values():
            score = torch.dot(user_emb, embeddings[i]).item()
            scores.append((i, score))

        scores.sort(key=lambda x: x[1], reverse=True)
        top_k = [i for i, _ in scores[:10]]

        hits = len(set(top_k) & user_test[u])

        precision.append(hits / 10)
        recall.append(hits / len(user_test[u]))

    print(f"Precision@10: {sum(precision)/len(precision):.4f}")
    print(f"Recall@10: {sum(recall)/len(recall):.4f}")


if __name__ == "__main__":
    evaluate()
