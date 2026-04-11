from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class TitleLang(str, Enum):
    en = "en"
    ta = "ta"
    both = "both"


class RecommendationItem(BaseModel):
    item_id: int
    title: str = Field(..., description="Primary title for requested language mode")
    title_en: str
    title_ta: str | None = None
    score: float = Field(..., description="Inner-product similarity after L2 normalize (higher is better)")
    reason: str
    genres: list[str] = Field(default_factory=list, description="Movie genres")


class RecommendResponse(BaseModel):
    user_id: int
    lang: str
    recommendations: list[RecommendationItem]


class HealthResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: str
    model_loaded: bool
    num_users: int
    num_items: int
    embedding_dim: int
    version: str
    model_type: str = ""
    faiss_index_type: str = ""


class ItemDetailResponse(BaseModel):
    item_id: int
    title: str
    title_en: str
    title_ta: str | None = None
    genres: list[str]
    release_date: str = Field(default="", description="MovieLens release date string")
    in_training_graph: bool = Field(
        ..., description="False if the movie never appears in the filtered training graph"
    )
    lang: str


class SimilarMovieItem(BaseModel):
    item_id: int
    title: str
    title_en: str
    title_ta: str | None = None
    score: float
    genres: list[str]


class ItemSimilarResponse(BaseModel):
    item_id: int
    title: str
    title_en: str
    title_ta: str | None = None
    genres: list[str]
    release_date: str = ""
    lang: str
    similar: list[SimilarMovieItem]


# ── Explainability Schemas ──────────────────────────────────────────


class AttentionNeighbor(BaseModel):
    """A single neighbor with its attention weight."""
    node_id: int
    label: str
    attention_weight: float


class ExplainResponse(BaseModel):
    """Structured explanation for a user-item recommendation pair."""
    user_id: int
    item_id: int
    title: str = ""
    explanation_text: str = Field(..., description="Human-readable explanation")
    bridge_movies: list[dict] = Field(
        default_factory=list,
        description="Movies from user's history similar to the recommendation",
    )
    co_rater_count: int = Field(
        0, description="Number of users who rated both the bridge movie and this item"
    )
    user_attention_neighbors: list[AttentionNeighbor] = Field(
        default_factory=list,
        description="Top attention neighbors of the user (GAT only)",
    )
    item_attention_neighbors: list[AttentionNeighbor] = Field(
        default_factory=list,
        description="Top attention neighbors of the item (GAT only)",
    )
    shared_bridge_neighbors: list[dict] = Field(
        default_factory=list,
        description="Neighbors that influence both user and item (GAT only)",
    )


# ── Evaluation Dashboard Schemas ────────────────────────────────────


class MetricPoint(BaseModel):
    """A single metric result for a model at a given K."""
    model: str
    k: int
    precision: float
    recall: float
    ndcg: float
    hit_rate: float
    mrr: float
    map_score: float


class EvaluationDashboard(BaseModel):
    """Complete evaluation results for visualization."""
    models: list[str]
    k_values: list[int]
    metrics: list[MetricPoint]
    best_model: str = ""
    best_ndcg_at_10: float = 0.0
