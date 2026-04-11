import logging
import random
from collections import defaultdict


import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split

from backend.config import settings
from backend.graph_builder import build_graph
from backend.model import GNNRec

logger = logging.getLogger(__name__)

# ── Hyperparameters ──────────────────────────────────────────────
SEED = 42
EPOCHS = 30
LEARNING_RATE = 1e-3
BATCH_SIZE = 1024
MAX_NEG_RETRIES = 1000


def build_user_item_dict(interactions):
    user_items = defaultdict(set)
    for u, i in interactions:
        user_items[u].add(i)
    return user_items


def sample_batch(interactions, user_items, item_ids, batch_size=BATCH_SIZE):
    batch = random.sample(interactions, min(batch_size, len(interactions)))

    users, pos_items, neg_items = [], [], []

    for (u, pos_i) in batch:
        neg_i = None
        for _ in range(MAX_NEG_RETRIES):
            candidate = random.choice(item_ids)
            if candidate not in user_items[u]:
                neg_i = candidate
                break
        if neg_i is None:
            # Fallback: pick any item not equal to the positive
            neg_i = random.choice(item_ids)

        users.append(u)
        pos_items.append(pos_i)
        neg_items.append(neg_i)

    return (
        torch.tensor(users),
        torch.tensor(pos_items),
        torch.tensor(neg_items),
    )


def train():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logger.info("Training started...")

    # Reproducibility
    random.seed(SEED)
    torch.manual_seed(SEED)

    _, edge_index, user_map, item_map, df = build_graph()

    train_df, _ = train_test_split(df, test_size=0.2, random_state=SEED)

    interactions = []
    for _, row in train_df.iterrows():
        u = user_map[row["user_id"]]
        i = item_map[row["item_id"]]
        interactions.append((u, i))

    user_items = build_user_item_dict(interactions)
    item_ids = list(item_map.values())
    num_nodes = len(user_map) + len(item_map)

    model = GNNRec(num_nodes)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    for epoch in range(EPOCHS):
        model.train()
        optimizer.zero_grad()

        embeddings = model(edge_index)

        users, pos_items, neg_items = sample_batch(
            interactions, user_items, item_ids, batch_size=BATCH_SIZE
        )

        user_emb = embeddings[users]
        pos_emb = embeddings[pos_items]
        neg_emb = embeddings[neg_items]

        pos_score = (user_emb * pos_emb).sum(dim=1)
        neg_score = (user_emb * neg_emb).sum(dim=1)
        diff = pos_score - neg_score
        loss = F.softplus(-diff).mean()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        logger.info("Epoch %d, Loss: %.4f", epoch, loss.item())

    out = settings.model_path
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out)
    logger.info("Model saved to %s", out)


if __name__ == "__main__":
    train()
