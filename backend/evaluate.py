"""
Comprehensive evaluation module for GNN and baseline recommenders.

Runs all models against the same test split using NDCG@K, Precision@K,
Recall@K, Hit Rate@K, MRR, and MAP, then prints a comparison table.
"""

from __future__ import annotations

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
from backend.metrics import RankingMetrics, evaluate_ranking
from backend.model import GNNRec
from backend.models import create_model

logger = logging.getLogger(__name__)


def _gnn_predict(
    model,
    edge_index,
    user_map: dict[int, int],
    item_map: dict[int, int],
    test_df: pd.DataFrame,
    max_k: int = 20,
) -> tuple[dict[int, list[int]], dict[int, set[int]]]:
    """Generate predictions and ground truth for a GNN model.

    Args:
        model: A trained GNN model.
        edge_index: Graph edge index.
        user_map: user_id -> node index mapping.
        item_map: item_id -> node index mapping.
        test_df: Test set DataFrame.
        max_k: Maximum number of predictions per user.

    Returns:
        (user_predictions, user_ground_truth) dicts keyed by user_id.
    """
    model.eval()
    with torch.no_grad():
        embeddings = model(edge_index)

    item_ids_sorted = sorted(item_map.keys(), key=lambda x: item_map[x])
    item_indices = torch.tensor([item_map[i] for i in item_ids_sorted], dtype=torch.long)
    item_emb_matrix = embeddings[item_indices]

    user_truth: dict[int, set[int]] = defaultdict(set)
    for _, row in test_df.iterrows():
        uid = int(row["user_id"])
        iid = int(row["item_id"])
        if uid in user_map and iid in item_map:
            user_truth[uid].add(iid)

    user_preds: dict[int, list[int]] = {}
    for uid in user_truth:
        if uid not in user_map:
            continue
        user_emb = embeddings[user_map[uid]].unsqueeze(0)
        scores = (user_emb @ item_emb_matrix.T).squeeze(0)
        top_idx = scores.topk(min(max_k, len(item_ids_sorted))).indices
        user_preds[uid] = [item_ids_sorted[i] for i in top_idx.tolist()]

    return user_preds, dict(user_truth)


def _print_comparison_table(
    results: dict[str, list[RankingMetrics]],
) -> str:
    """Format results as a markdown comparison table.

    Args:
        results: Dict of model_name -> list of RankingMetrics.

    Returns:
        Formatted markdown table string.
    """
    rows = []
    for model_name, metrics_list in results.items():
        for m in metrics_list:
            rows.append({
                "Model": model_name,
                **m.to_dict(),
            })

    df = pd.DataFrame(rows)
    table = df.to_markdown(index=False, floatfmt=".4f")
    return table


def evaluate(
    include_baselines: bool = True,
    save_results: bool = True,
) -> dict[str, list[RankingMetrics]]:
    """Run full evaluation of GNN model and baselines.

    Args:
        include_baselines: If True, also train and evaluate baseline models.
        save_results: If True, save results to ``results/`` directory.

    Returns:
        Dict of model_name -> list[RankingMetrics].
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    logger.info("=" * 60)
    logger.info("COMPREHENSIVE MODEL EVALUATION")
    logger.info("=" * 60)

    # Build graph and split data
    num_nodes, edge_index, user_map, item_map, df = build_graph()
    split = random_split(df, test_ratio=settings.test_ratio, val_ratio=settings.val_ratio, seed=settings.seed)
    k_values = settings.eval_k_list()
    max_k = max(k_values)
    total_items = len(item_map)

    all_results: dict[str, list[RankingMetrics]] = {}

    # ── 1. GNN Model (new architecture) ─────────────────────────────
    logger.info("\n--- Evaluating GNN (%s) ---", settings.model_type)
    model_path = settings.model_path
    if model_path.is_file():
        try:
            # Try loading as new model first
            model = create_model(
                settings.model_type,
                num_nodes,
                emb_dim=settings.embedding_dim,
                hidden_dim=settings.hidden_dim,
                out_dim=settings.output_dim,
                num_heads=settings.num_heads,
                num_layers=settings.num_layers,
                dropout=settings.dropout,
            )
            state = torch.load(model_path, map_location="cpu", weights_only=True)
            model.load_state_dict(state)
            model_name = f"GAT (enhanced)"
        except (RuntimeError, TypeError):
            # Fallback to legacy model
            try:
                model = GNNRec(num_nodes)
                try:
                    state = torch.load(model_path, map_location="cpu", weights_only=True)
                except TypeError:
                    state = torch.load(model_path, map_location="cpu")
                model.load_state_dict(state)
                model_name = "GAT (legacy)"
            except Exception as e:
                logger.error("Could not load model: %s", e)
                model = None
                model_name = "GAT (failed)"

        if model is not None:
            preds, truth = _gnn_predict(
                model, edge_index, user_map, item_map, split.test_df, max_k=max_k
            )
            gnn_metrics = evaluate_ranking(preds, truth, k_values=k_values, total_items=total_items)
            all_results[model_name] = gnn_metrics
    else:
        logger.warning("No model checkpoint found at %s, skipping GNN evaluation", model_path)

    # ── 2. Baseline Models ──────────────────────────────────────────
    if include_baselines:
        # Popularity
        logger.info("\n--- Training & Evaluating Popularity Baseline ---")
        pop = PopularityRecommender()
        pop.fit(split.train_df)
        test_users = split.test_df["user_id"].unique().tolist()
        pop_preds = pop.recommend_all(test_users, k=max_k)

        pop_truth: dict[int, set[int]] = defaultdict(set)
        for _, row in split.test_df.iterrows():
            pop_truth[int(row["user_id"])].add(int(row["item_id"]))

        pop_metrics = evaluate_ranking(pop_preds, dict(pop_truth), k_values=k_values, total_items=total_items)
        all_results["Popularity"] = pop_metrics

        # Matrix Factorization
        logger.info("\n--- Training & Evaluating MF-BPR Baseline ---")
        mf = MatrixFactorization(
            emb_dim=settings.embedding_dim,
            epochs=settings.epochs,
            lr=settings.learning_rate,
            seed=settings.seed,
        )
        mf.fit(split.train_df)
        mf_preds = mf.recommend_all(test_users, k=max_k)
        mf_metrics = evaluate_ranking(mf_preds, dict(pop_truth), k_values=k_values, total_items=total_items)
        all_results["MF-BPR"] = mf_metrics

        # Item-CF
        logger.info("\n--- Training & Evaluating Item-CF Baseline ---")
        icf = ItemCFRecommender(top_n_similar=50)
        icf.fit(split.train_df)
        icf_preds = icf.recommend_all(test_users, k=max_k)
        icf_metrics = evaluate_ranking(icf_preds, dict(pop_truth), k_values=k_values, total_items=total_items)
        all_results["Item-CF"] = icf_metrics

    # ── Print Results ───────────────────────────────────────────────
    logger.info("\n" + "=" * 60)
    logger.info("COMPARISON RESULTS")
    logger.info("=" * 60)
    table = _print_comparison_table(all_results)
    print("\n" + table + "\n")

    # Save results
    if save_results:
        results_dir = settings.results_dir
        results_dir.mkdir(parents=True, exist_ok=True)
        results_file = results_dir / "evaluation_results.json"
        serializable = {
            name: [m.to_dict() for m in metrics]
            for name, metrics in all_results.items()
        }
        results_file.write_text(json.dumps(serializable, indent=2))
        logger.info("Results saved to %s", results_file)

        # Also save as CSV
        rows = []
        for name, metrics_list in all_results.items():
            for m in metrics_list:
                rows.append({"Model": name, **m.to_dict()})
        pd.DataFrame(rows).to_csv(results_dir / "evaluation_results.csv", index=False)

    return all_results


if __name__ == "__main__":
    evaluate()
