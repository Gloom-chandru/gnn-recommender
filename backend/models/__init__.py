"""
GNN model implementations for recommendation.

Provides a unified interface for GAT, LightGCN, GraphSAGE, and NGCF architectures.
"""

from backend.models.base import BaseGNN
from backend.models.gat import GATRec
from backend.models.lightgcn import LightGCNRec
from backend.models.graphsage import GraphSAGERec
from backend.models.ngcf import NGCFRec

MODEL_REGISTRY: dict[str, type[BaseGNN]] = {
    "gat": GATRec,
    "lightgcn": LightGCNRec,
    "graphsage": GraphSAGERec,
    "ngcf": NGCFRec,
}


def create_model(model_type: str, num_nodes: int, **kwargs) -> BaseGNN:
    """Factory function to create a GNN model by name.

    Args:
        model_type: One of 'gat', 'lightgcn', 'graphsage', 'ngcf'.
        num_nodes: Total number of nodes (users + items) in the graph.
        **kwargs: Model-specific keyword arguments (emb_dim, num_heads, etc.)

    Returns:
        An instance of the requested GNN model.

    Raises:
        ValueError: If model_type is not recognized.
    """
    cls = MODEL_REGISTRY.get(model_type.lower())
    if cls is None:
        raise ValueError(
            f"Unknown model_type='{model_type}'. "
            f"Available: {list(MODEL_REGISTRY.keys())}"
        )
    return cls(num_nodes=num_nodes, **kwargs)
