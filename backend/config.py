from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "GNN Recommender API"
    debug: bool = False
    cors_origins: str = (
        "http://localhost:8501,http://127.0.0.1:8501,"
        "http://localhost:3000,http://127.0.0.1:3000"
    )
    default_top_k: int = 10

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

    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
