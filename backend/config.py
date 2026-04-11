"""
Centralized configuration for the GNN Recommender system.

All settings are controllable via environment variables or a `.env` file.
Experiment hyperparameters, model architecture choices, FAISS backend,
caching, and authentication are all defined here for full reproducibility.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application-wide settings loaded from environment / .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        protected_namespaces=("settings_",),
    )

    # ── General ──────────────────────────────────────────────────────
    app_name: str = "GNN Recommender API"
    debug: bool = False
    cors_origins: str = (
        "http://localhost:8501,http://127.0.0.1:8501,"
        "http://localhost:3000,http://127.0.0.1:3000"
    )
    default_top_k: int = 10

    # ── Reproducibility ──────────────────────────────────────────────
    seed: int = 42

    # ── Training Hyperparameters ─────────────────────────────────────
    epochs: int = 30
    learning_rate: float = 1e-3
    batch_size: int = 1024
    weight_decay: float = 1e-5
    max_neg_retries: int = 1000
    grad_clip_norm: float = 1.0

    # ── Model Architecture ───────────────────────────────────────────
    model_type: Literal["gat", "lightgcn", "graphsage", "ngcf"] = "gat"
    embedding_dim: int = 64
    hidden_dim: int = 64
    output_dim: int = 32
    num_layers: int = 2
    num_heads: int = 4
    dropout: float = 0.1
    use_residual: bool = True

    # ── Data Split ───────────────────────────────────────────────────
    test_ratio: float = 0.2
    val_ratio: float = 0.1
    min_rating: int = 4

    # ── Evaluation ───────────────────────────────────────────────────
    eval_k_values: str = "5,10,20"

    # ── FAISS ────────────────────────────────────────────────────────
    faiss_index_type: Literal["flat", "ivf", "hnsw"] = "flat"
    faiss_nlist: int = 100  # IVF clusters
    faiss_nprobe: int = 10  # IVF search probes
    faiss_m: int = 32  # HNSW connections per layer
    faiss_ef_construction: int = 200  # HNSW build quality
    faiss_ef_search: int = 64  # HNSW search quality

    # ── API / Caching ────────────────────────────────────────────────
    cache_ttl: int = 300  # seconds
    cache_max_size: int = 1000
    rate_limit_per_minute: int = 60

    # ── Authentication ───────────────────────────────────────────────
    api_key: str = ""  # empty = no auth required
    api_key_header: str = "X-API-Key"

    # ── Experiment Tracking ──────────────────────────────────────────
    use_tensorboard: bool = False
    tensorboard_log_dir: str = "runs"
    experiment_name: str = "default"

    # ── Paths ────────────────────────────────────────────────────────
    @property
    def base_dir(self) -> Path:
        return _ROOT

    @property
    def data_dir(self) -> Path:
        return self.base_dir / "data"

    @property
    def model_path(self) -> Path:
        return self.base_dir / "models" / "saved_model.pt"

    @property
    def ml100k_dir(self) -> Path:
        return self.data_dir / "ml-100k"

    @property
    def bilingual_titles_path(self) -> Path:
        return self.data_dir / "bilingual_titles.csv"

    @property
    def tamil_movies_path(self) -> Path:
        return self.data_dir / "tamil_movies.csv"

    @property
    def results_dir(self) -> Path:
        return self.base_dir / "results"

    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    def eval_k_list(self) -> list[int]:
        return [int(k.strip()) for k in self.eval_k_values.split(",")]


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
