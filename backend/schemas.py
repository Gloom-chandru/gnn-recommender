from pydantic import BaseModel, ConfigDict, Field


class RecommendationItem(BaseModel):
    item_id: int
    title: str
    score: float = Field(..., description="Inner-product similarity after L2 normalize (higher is better)")
    reason: str


class RecommendResponse(BaseModel):
    user_id: int
    recommendations: list[RecommendationItem]


class HealthResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: str
    model_loaded: bool
    num_users: int
    num_items: int
    embedding_dim: int
    version: str
