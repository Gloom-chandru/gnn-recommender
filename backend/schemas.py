from enum import Enum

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
