import torch
import random
from collections import defaultdict
from sklearn.model_selection import train_test_split

from backend.graph_builder import build_graph
from backend.model import GNNRec


def build_user_item_dict(interactions):
    user_items = defaultdict(set)
    for u, i in interactions:
        user_items[u].add(i)
    return user_items


def sample_batch(interactions, user_items, item_ids, batch_size=1024):
    batch = random.sample(interactions, batch_size)

    users, pos_items, neg_items = [], [], []

    for (u, pos_i) in batch:
        while True:
            neg_i = random.choice(item_ids)
            if neg_i not in user_items[u]:
                break

        users.append(u)
        pos_items.append(pos_i)
        neg_items.append(neg_i)

    return (
        torch.tensor(users),
        torch.tensor(pos_items),
        torch.tensor(neg_items)
    )


def train():
    print("🚀 Training started...")

    x, edge_index, user_map, item_map, df = build_graph()

    train_df, _ = train_test_split(df, test_size=0.2, random_state=42)

    interactions = []
    for _, row in train_df.iterrows():
        u = user_map[row["user_id"]]
        i = item_map[row["item_id"]]
        interactions.append((u, i))

    user_items = build_user_item_dict(interactions)
    item_ids = list(item_map.values())

    model = GNNRec(x.shape[0])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)

    for epoch in range(20):
        model.train()
        optimizer.zero_grad()

        embeddings = model(edge_index)

        users, pos_items, neg_items = sample_batch(
            interactions, user_items, item_ids, batch_size=1024
        )

        user_emb = embeddings[users]
        pos_emb = embeddings[pos_items]
        neg_emb = embeddings[neg_items]

        loss = -torch.log(
            torch.sigmoid(
                (user_emb * pos_emb).sum(dim=1) -
                (user_emb * neg_emb).sum(dim=1)
            )
        ).mean()

        loss.backward()
        optimizer.step()

        print(f"Epoch {epoch}, Loss: {loss.item():.4f}")

    torch.save(model.state_dict(), "models/saved_model.pt")
    print("✅ Model saved successfully!")


if __name__ == "__main__":
    train()