"""
Training pipeline for GNN recommender models.

Supports:
- Multiple GNN architectures (GAT, LightGCN, GraphSAGE) via config
- BPR loss with L2 regularization
- Train/validation/test splits with early stopping
- TensorBoard experiment tracking (optional)
- Reproducible via seed control
"""

from __future__ import annotations

import logging
import random
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

from backend.config import settings
from backend.data_split import random_split
from backend.graph_builder import build_graph
from backend.metrics import evaluate_ranking
from backend.models import create_model

logger = logging.getLogger(__name__)


def build_user_item_dict(interactions: list[tuple[int, int]]) -> dict[int, set[int]]:
    """Build user -> set of interacted item node indices."""
    user_items: dict[int, set[int]] = defaultdict(set)
    for u, i in interactions:
        user_items[u].add(i)
    return user_items


def sample_batch(
    interactions: list[tuple[int, int]],
    user_items: dict[int, set[int]],
    item_ids: list[int],
    batch_size: int = 1024,
    max_retries: int = 1000,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample a BPR training batch with negative sampling.

    Args:
        interactions: List of (user_node_idx, positive_item_node_idx).
        user_items: Dict of user_node_idx -> set of positive item indices.
        item_ids: All item node indices for negative sampling.
        batch_size: Number of triplets to sample.
        max_retries: Max attempts to find a valid negative per positive.

    Returns:
        Tuple of (users, pos_items, neg_items) tensors.
    """
    batch = random.sample(interactions, min(batch_size, len(interactions)))
    users, pos_items, neg_items = [], [], []

    for u, pos_i in batch:
        neg_i = None
        for _ in range(max_retries):
            candidate = random.choice(item_ids)
            if candidate not in user_items[u]:
                neg_i = candidate
                break
        if neg_i is None:
            neg_i = random.choice(item_ids)

        users.append(u)
        pos_items.append(pos_i)
        neg_items.append(neg_i)

    return (
        torch.tensor(users),
        torch.tensor(pos_items),
        torch.tensor(neg_items),
    )


def _build_interactions(
    df, user_map: dict[int, int], item_map: dict[int, int]
) -> list[tuple[int, int]]:
    """Convert DataFrame rows to (user_node_idx, item_node_idx) pairs."""
    interactions = []
    for _, row in df.iterrows():
        u = user_map.get(row["user_id"])
        i = item_map.get(row["item_id"])
        if u is not None and i is not None:
            interactions.append((u, i))
    return interactions


def _evaluate_on_split(
    model,
    edge_index,
    val_df,
    user_map,
    item_map,
    k_values,
):
    """Run ranking evaluation on a held-out split.

    Returns:
        List of RankingMetrics for each K value.
    """
    model.eval()
    with torch.no_grad():
        embeddings = model(edge_index)

    item_indices = sorted(item_map.values())
    item_emb_matrix = embeddings[torch.tensor(item_indices, dtype=torch.long)]

    user_preds: dict[int, list[int]] = {}
    user_truth: dict[int, set[int]] = defaultdict(set)

    for _, row in val_df.iterrows():
        uid = row["user_id"]
        iid = row["item_id"]
        if uid in user_map and iid in item_map:
            user_truth[user_map[uid]].add(item_map[iid])

    for u_node in user_truth:
        user_emb = embeddings[u_node].unsqueeze(0)
        scores = (user_emb @ item_emb_matrix.T).squeeze(0)
        max_k = max(k_values)
        top_k_idx = scores.topk(min(max_k, len(item_indices))).indices
        user_preds[u_node] = [item_indices[i] for i in top_k_idx.tolist()]

    return evaluate_ranking(
        user_preds,
        dict(user_truth),
        k_values=k_values,
        total_items=len(item_map),
    )


def train(
    model_type: str | None = None,
    epochs: int | None = None,
    lr: float | None = None,
    emb_dim: int | None = None,
    hidden_dim: int | None = None,
    out_dim: int | None = None,
    num_heads: int | None = None,
    num_layers: int | None = None,
    dropout: float | None = None,
    save_path: Path | None = None,
) -> dict:
    """Main training entry point.

    All parameters default to ``settings`` values when not provided,
    allowing both CLI and programmatic (ablation) usage.

    Args:
        model_type: GNN architecture name.
        epochs: Number of training epochs.
        lr: Learning rate.
        emb_dim: Embedding dimension.
        hidden_dim: Hidden dimension.
        out_dim: Output dimension.
        num_heads: Attention heads (GAT only).
        num_layers: Number of GNN layers.
        dropout: Dropout rate.
        save_path: Path to save the trained model.

    Returns:
        Dict with training stats and validation metrics.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    # Resolve parameters
    _model_type = model_type or settings.model_type
    _epochs = epochs or settings.epochs
    _lr = lr or settings.learning_rate
    _emb_dim = emb_dim or settings.embedding_dim
    _hidden_dim = hidden_dim or settings.hidden_dim
    _out_dim = out_dim or settings.output_dim
    _num_heads = num_heads or settings.num_heads
    _num_layers = num_layers or settings.num_layers
    _dropout = dropout if dropout is not None else settings.dropout
    _save_path = save_path or settings.model_path

    logger.info(
        "Training %s | emb=%d, hidden=%d, out=%d, heads=%d, layers=%d, "
        "dropout=%.2f, lr=%.5f, epochs=%d",
        _model_type, _emb_dim, _hidden_dim, _out_dim,
        _num_heads, _num_layers, _dropout, _lr, _epochs,
    )

    # Reproducibility
    random.seed(settings.seed)
    torch.manual_seed(settings.seed)

    # Build graph
    _, edge_index, user_map, item_map, df = build_graph()
    num_nodes = len(user_map) + len(item_map)

    # Split data
    split = random_split(
        df,
        test_ratio=settings.test_ratio,
        val_ratio=settings.val_ratio,
        seed=settings.seed,
    )

    train_interactions = _build_interactions(split.train_df, user_map, item_map)
    user_items = build_user_item_dict(train_interactions)
    item_ids = list(item_map.values())

    # Create model — each architecture accepts different kwargs
    if _model_type == "lightgcn":
        model_kwargs = {"emb_dim": _emb_dim, "num_layers": _num_layers, "dropout": _dropout}
    elif _model_type == "ngcf":
        model_kwargs = {
            "emb_dim": _emb_dim,
            "hidden_dim": _hidden_dim,
            "out_dim": _out_dim,
            "num_layers": _num_layers,
            "dropout": _dropout,
        }
    else:
        # GAT and GraphSAGE
        model_kwargs = {
            "emb_dim": _emb_dim,
            "hidden_dim": _hidden_dim,
            "out_dim": _out_dim,
            "num_heads": _num_heads,
            "num_layers": _num_layers,
            "dropout": _dropout,
        }

    model = create_model(_model_type, num_nodes, **model_kwargs)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=_lr,
        weight_decay=settings.weight_decay,
    )

    # Optional TensorBoard
    writer = None
    if settings.use_tensorboard:
        try:
            from torch.utils.tensorboard import SummaryWriter
            log_dir = Path(settings.tensorboard_log_dir) / settings.experiment_name
            writer = SummaryWriter(log_dir=str(log_dir))
            logger.info("TensorBoard logging to %s", log_dir)
        except ImportError:
            logger.warning("TensorBoard not installed, skipping logging")

    # Training loop
    best_val_ndcg = 0.0
    train_losses: list[float] = []
    start_time = time.time()

    for epoch in range(_epochs):
        model.train()
        optimizer.zero_grad()

        embeddings = model(edge_index)

        users, pos_items, neg_items = sample_batch(
            train_interactions,
            user_items,
            item_ids,
            batch_size=settings.batch_size,
            max_retries=settings.max_neg_retries,
        )

        user_emb = embeddings[users]
        pos_emb = embeddings[pos_items]
        neg_emb = embeddings[neg_items]

        loss = model.bpr_loss(user_emb, pos_emb, neg_emb, reg_weight=settings.weight_decay)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=settings.grad_clip_norm)
        optimizer.step()

        train_losses.append(loss.item())

        if writer:
            writer.add_scalar("Loss/train", loss.item(), epoch)

        # Validation every 5 epochs
        if (epoch + 1) % 5 == 0 or epoch == _epochs - 1:
            val_metrics = _evaluate_on_split(
                model, edge_index, split.val_df, user_map, item_map,
                k_values=[10],
            )
            val_ndcg = val_metrics[0].ndcg if val_metrics else 0.0

            logger.info(
                "Epoch %d/%d | Loss: %.4f | Val NDCG@10: %.4f",
                epoch + 1, _epochs, loss.item(), val_ndcg,
            )

            if writer:
                writer.add_scalar("NDCG@10/val", val_ndcg, epoch)

            if val_ndcg > best_val_ndcg:
                best_val_ndcg = val_ndcg
                _save_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), _save_path)
                logger.info("  ↑ Best val NDCG — checkpoint saved to %s", _save_path)
        else:
            logger.info("Epoch %d/%d | Loss: %.4f", epoch + 1, _epochs, loss.item())

    # If no checkpoint was saved during validation, save the final model
    if best_val_ndcg == 0.0:
        _save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), _save_path)
        logger.info("Final model saved to %s", _save_path)

    elapsed = time.time() - start_time
    logger.info(
        "Training complete in %.1fs | Best Val NDCG@10: %.4f",
        elapsed, best_val_ndcg,
    )

    # Test evaluation
    logger.info("Running test evaluation...")
    test_metrics = _evaluate_on_split(
        model, edge_index, split.test_df, user_map, item_map,
        k_values=settings.eval_k_list(),
    )
    for m in test_metrics:
        logger.info("  Test %s", m)

    if writer:
        for m in test_metrics:
            for name, val in m.to_dict().items():
                writer.add_scalar(f"Test/{name}", val, _epochs)
        writer.close()

    return {
        "model_type": _model_type,
        "epochs": _epochs,
        "train_losses": train_losses,
        "best_val_ndcg": best_val_ndcg,
        "test_metrics": [m.to_dict() for m in test_metrics],
        "elapsed_seconds": elapsed,
    }


if __name__ == "__main__":
    train()
