"""
Ablation study runner for GNN recommender models.

Systematically varies one hyperparameter at a time while keeping
others fixed, then collects evaluation metrics for comparison.

Supported ablation dimensions:
- Number of GNN layers (1, 2, 3, 4)
- Embedding dimension (16, 32, 64, 128)
- Number of attention heads (1, 2, 4, 8) — GAT only
- Model architecture (GAT, LightGCN, GraphSAGE)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from backend.config import settings
from backend.train import train

logger = logging.getLogger(__name__)


ABLATION_CONFIGS = {
    "num_layers": {
        "param": "num_layers",
        "values": [1, 2, 3, 4],
        "description": "Effect of GNN depth",
    },
    "embedding_dim": {
        "param": "emb_dim",
        "values": [16, 32, 64, 128],
        "description": "Effect of embedding dimensionality",
    },
    "num_heads": {
        "param": "num_heads",
        "values": [1, 2, 4, 8],
        "description": "Effect of attention heads (GAT only)",
        "model_filter": ["gat"],
    },
    "model_type": {
        "param": "model_type",
        "values": ["gat", "lightgcn", "graphsage"],
        "description": "Architecture comparison",
    },
    "dropout": {
        "param": "dropout",
        "values": [0.0, 0.1, 0.2, 0.3, 0.5],
        "description": "Effect of dropout regularization",
    },
}


def run_ablation(
    dimension: str,
    epochs: int | None = None,
    save_dir: Path | None = None,
) -> pd.DataFrame:
    """Run an ablation study on a single dimension.

    Args:
        dimension: Key from ABLATION_CONFIGS (e.g., 'num_layers').
        epochs: Override training epochs (use fewer for faster ablation).
        save_dir: Directory to save results.

    Returns:
        DataFrame with ablation results.
    """
    if dimension not in ABLATION_CONFIGS:
        raise ValueError(
            f"Unknown ablation dimension '{dimension}'. "
            f"Available: {list(ABLATION_CONFIGS.keys())}"
        )

    config = ABLATION_CONFIGS[dimension]
    param_name = config["param"]
    values = config["values"]
    _epochs = epochs or min(settings.epochs, 15)  # Faster ablation
    _save_dir = save_dir or settings.results_dir / "ablation"
    _save_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("ABLATION STUDY: %s", config["description"])
    logger.info("Varying: %s = %s", param_name, values)
    logger.info("=" * 60)

    results = []
    for val in values:
        logger.info("\n--- %s = %s ---", param_name, val)

        # Build training kwargs
        kwargs = {"epochs": _epochs}
        kwargs[param_name] = val

        # Set save path per ablation run
        kwargs["save_path"] = _save_dir / f"model_{param_name}_{val}.pt"

        try:
            result = train(**kwargs)
            row = {
                "dimension": dimension,
                param_name: val,
                "model_type": result["model_type"],
                "epochs": result["epochs"],
                "best_val_ndcg": result["best_val_ndcg"],
                "elapsed_seconds": result["elapsed_seconds"],
            }
            # Flatten test metrics
            for metric_dict in result.get("test_metrics", []):
                row.update(metric_dict)
            results.append(row)
        except Exception as e:
            logger.error("Ablation %s=%s failed: %s", param_name, val, e)
            results.append({
                "dimension": dimension,
                param_name: val,
                "error": str(e),
            })

    # Save and display
    df = pd.DataFrame(results)
    csv_path = _save_dir / f"ablation_{dimension}.csv"
    df.to_csv(csv_path, index=False)
    logger.info("\nAblation results saved to %s", csv_path)
    print(f"\n{config['description']}:")
    print(df.to_markdown(index=False, floatfmt=".4f"))

    return df


def run_full_ablation(epochs: int | None = None) -> dict[str, pd.DataFrame]:
    """Run ablation studies across all dimensions.

    Args:
        epochs: Override training epochs per experiment.

    Returns:
        Dict of dimension_name -> results DataFrame.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    all_results = {}

    for dim in ABLATION_CONFIGS:
        try:
            all_results[dim] = run_ablation(dim, epochs=epochs)
        except Exception as e:
            logger.error("Ablation '%s' failed entirely: %s", dim, e)

    # Save combined summary
    save_dir = settings.results_dir / "ablation"
    save_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        dim: df.to_dict(orient="records")
        for dim, df in all_results.items()
    }
    (save_dir / "ablation_summary.json").write_text(json.dumps(summary, indent=2, default=str))

    return all_results


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        run_ablation(sys.argv[1])
    else:
        run_full_ablation(epochs=10)
