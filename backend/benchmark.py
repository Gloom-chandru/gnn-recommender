"""
Comprehensive benchmark runner for all GNN and baseline models.

Trains each model from scratch and evaluates on the same test split,
producing a unified comparison table and charts.

Usage:
    PYTHONPATH=. python backend/benchmark.py
    PYTHONPATH=. python backend/benchmark.py --epochs 20
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd
import torch

from backend.baselines import ItemCFRecommender, MatrixFactorization, PopularityRecommender
from backend.config import settings
from backend.data_split import random_split
from backend.graph_builder import build_graph
from backend.metrics import evaluate_ranking
from backend.models import create_model
from backend.train import (
    _build_interactions,
    _evaluate_on_split,
    build_user_item_dict,
    sample_batch,
)

logger = logging.getLogger(__name__)

GNN_ARCHITECTURES = {
    "GAT": {
        "model_type": "gat",
        "kwargs": {
            "emb_dim": 64, "hidden_dim": 64, "out_dim": 32,
            "num_heads": 4, "num_layers": 2, "dropout": 0.1,
        },
    },
    "LightGCN": {
        "model_type": "lightgcn",
        "kwargs": {"emb_dim": 64, "num_layers": 3, "dropout": 0.0},
    },
    "GraphSAGE": {
        "model_type": "graphsage",
        "kwargs": {
            "emb_dim": 64, "hidden_dim": 64, "out_dim": 32,
            "num_layers": 2, "dropout": 0.1,
        },
    },
    "NGCF": {
        "model_type": "ngcf",
        "kwargs": {
            "emb_dim": 64, "hidden_dim": 64, "out_dim": 32,
            "num_layers": 3, "dropout": 0.1,
        },
    },
}


def _train_gnn(
    model_type: str,
    model_kwargs: dict,
    num_nodes: int,
    edge_index,
    train_interactions,
    user_items,
    item_ids,
    val_df,
    user_map,
    item_map,
    epochs: int = 30,
    lr: float = 1e-3,
) -> tuple:
    """Train a single GNN model and return (model, train_losses, best_val_ndcg)."""
    import random
    random.seed(settings.seed)
    torch.manual_seed(settings.seed)

    model = create_model(model_type, num_nodes, **model_kwargs)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=settings.weight_decay)

    best_val_ndcg = 0.0
    best_state = None
    train_losses = []

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        embeddings = model(edge_index)

        users, pos_items, neg_items = sample_batch(
            train_interactions, user_items, item_ids,
            batch_size=settings.batch_size,
        )

        loss = model.bpr_loss(
            embeddings[users], embeddings[pos_items], embeddings[neg_items],
            reg_weight=settings.weight_decay,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        train_losses.append(loss.item())

        if (epoch + 1) % 5 == 0 or epoch == epochs - 1:
            val_metrics = _evaluate_on_split(
                model, edge_index, val_df, user_map, item_map, k_values=[10],
            )
            val_ndcg = val_metrics[0].ndcg if val_metrics else 0.0
            logger.info(
                "  Epoch %d/%d | Loss: %.4f | Val NDCG@10: %.4f",
                epoch + 1, epochs, loss.item(), val_ndcg,
            )
            if val_ndcg > best_val_ndcg:
                best_val_ndcg = val_ndcg
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state:
        model.load_state_dict(best_state)

    return model, train_losses, best_val_ndcg


def run_benchmark(epochs: int = 30) -> dict:
    """Run full benchmark comparing all GNN architectures + baselines.

    Returns:
        Dict with all results serializable to JSON.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    logger.info("=" * 70)
    logger.info("COMPREHENSIVE BENCHMARK: 4 GNN Architectures + 3 Baselines")
    logger.info("=" * 70)

    # Build graph and split
    num_nodes, edge_index, user_map, item_map, df = build_graph()
    split = random_split(df, test_ratio=settings.test_ratio, val_ratio=settings.val_ratio, seed=settings.seed)
    k_values = settings.eval_k_list()
    max_k = max(k_values)
    total_items = len(item_map)

    train_interactions = _build_interactions(split.train_df, user_map, item_map)
    user_items = build_user_item_dict(train_interactions)
    item_ids = list(item_map.values())

    all_results = {}
    timing = {}

    # ── GNN Models ──────────────────────────────────────────────────
    for name, config in GNN_ARCHITECTURES.items():
        logger.info("\n" + "─" * 50)
        logger.info("Training %s...", name)
        logger.info("─" * 50)

        t0 = time.time()
        model, losses, val_ndcg = _train_gnn(
            config["model_type"], config["kwargs"],
            num_nodes, edge_index,
            train_interactions, user_items, item_ids,
            split.val_df, user_map, item_map,
            epochs=epochs,
        )
        elapsed = time.time() - t0
        timing[name] = elapsed

        # Test evaluation
        model.eval()
        with torch.no_grad():
            embeddings = model(edge_index)

        # Generate predictions
        item_ids_sorted = sorted(item_map.keys(), key=lambda x: item_map[x])
        item_indices = torch.tensor([item_map[i] for i in item_ids_sorted], dtype=torch.long)
        item_emb = embeddings[item_indices]

        user_truth: dict[int, set[int]] = defaultdict(set)
        for _, row in split.test_df.iterrows():
            uid = int(row["user_id"])
            iid = int(row["item_id"])
            if uid in user_map and iid in item_map:
                user_truth[uid].add(iid)

        user_preds = {}
        for uid in user_truth:
            if uid not in user_map:
                continue
            ue = embeddings[user_map[uid]].unsqueeze(0)
            scores = (ue @ item_emb.T).squeeze(0)
            top_idx = scores.topk(min(max_k, len(item_ids_sorted))).indices
            user_preds[uid] = [item_ids_sorted[i] for i in top_idx.tolist()]

        metrics = evaluate_ranking(user_preds, dict(user_truth), k_values=k_values, total_items=total_items)
        all_results[name] = [m.to_dict() for m in metrics]

        # Count parameters
        params = sum(p.numel() for p in model.parameters())
        logger.info("  %s: %d params, %.1fs, best val NDCG@10=%.4f", name, params, elapsed, val_ndcg)

        # Save model
        save_dir = settings.results_dir / "benchmark_models"
        save_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), save_dir / f"{name.lower()}.pt")

    # ── Baselines ───────────────────────────────────────────────────
    test_users = split.test_df["user_id"].unique().tolist()
    test_truth: dict[int, set[int]] = defaultdict(set)
    for _, row in split.test_df.iterrows():
        test_truth[int(row["user_id"])].add(int(row["item_id"]))

    # Popularity
    logger.info("\n--- Popularity Baseline ---")
    pop = PopularityRecommender()
    pop.fit(split.train_df)
    pop_preds = pop.recommend_all(test_users, k=max_k)
    pop_metrics = evaluate_ranking(pop_preds, dict(test_truth), k_values=k_values, total_items=total_items)
    all_results["Popularity"] = [m.to_dict() for m in pop_metrics]

    # MF-BPR
    logger.info("--- MF-BPR Baseline ---")
    mf = MatrixFactorization(emb_dim=64, epochs=epochs, lr=1e-3, seed=settings.seed)
    mf.fit(split.train_df)
    mf_preds = mf.recommend_all(test_users, k=max_k)
    mf_metrics = evaluate_ranking(mf_preds, dict(test_truth), k_values=k_values, total_items=total_items)
    all_results["MF-BPR"] = [m.to_dict() for m in mf_metrics]

    # Item-CF
    logger.info("--- Item-CF Baseline ---")
    icf = ItemCFRecommender(top_n_similar=50)
    icf.fit(split.train_df)
    icf_preds = icf.recommend_all(test_users, k=max_k)
    icf_metrics = evaluate_ranking(icf_preds, dict(test_truth), k_values=k_values, total_items=total_items)
    all_results["Item-CF"] = [m.to_dict() for m in icf_metrics]

    # ── Save and Print ──────────────────────────────────────────────
    results_dir = settings.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)

    # Save as evaluation_results.json (compatible with dashboard)
    (results_dir / "evaluation_results.json").write_text(json.dumps(all_results, indent=2))

    # Save as CSV
    rows = []
    for model_name, metric_dicts in all_results.items():
        for m in metric_dicts:
            rows.append({"Model": model_name, **m})
    df_results = pd.DataFrame(rows)
    df_results.to_csv(results_dir / "evaluation_results.csv", index=False)

    # Print comparison table
    logger.info("\n" + "=" * 70)
    logger.info("BENCHMARK RESULTS")
    logger.info("=" * 70)
    print("\n" + df_results.to_markdown(index=False, floatfmt=".4f") + "\n")

    # Print timing
    if timing:
        logger.info("Training times:")
        for name, t in timing.items():
            logger.info("  %s: %.1f seconds", name, t)

    logger.info("Results saved to %s", results_dir)
    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run comprehensive model benchmark")
    parser.add_argument("--epochs", type=int, default=30, help="Training epochs per model")
    args = parser.parse_args()
    run_benchmark(epochs=args.epochs)
