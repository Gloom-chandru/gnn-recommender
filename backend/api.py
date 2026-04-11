"""
FastAPI backend for the GNN Recommender system.

Features:
- Personalized recommendations via FAISS retrieval
- Item detail and similarity endpoints
- Attention-based explainability endpoint
- Cold start recommendations for new users
- In-memory LRU caching with configurable TTL
- API key authentication (optional)
- Rate limiting
- Comprehensive health checks
"""

from __future__ import annotations

import hashlib
import logging
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from functools import wraps
from typing import Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend import __version__
from backend.config import settings
from backend.i18n import format_genres, format_movie_title, normalize_lang
from backend.schemas import (
    HealthResponse,
    ItemDetailResponse,
    ItemSimilarResponse,
    RecommendResponse,
    RecommendationItem,
    SimilarMovieItem,
    TitleLang,
)
from backend.service import (
    RecommenderService,
    get_recommender,
    init_recommender,
    shutdown_recommender,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ── LRU Cache with TTL ──────────────────────────────────────────────


class TTLCache:
    """Simple in-memory LRU cache with time-to-live expiration.

    Args:
        max_size: Maximum number of entries.
        ttl: Time-to-live in seconds.
    """

    def __init__(self, max_size: int = 1000, ttl: int = 300) -> None:
        self._cache: OrderedDict[str, tuple[float, object]] = OrderedDict()
        self._max_size = max_size
        self._ttl = ttl
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> object | None:
        if key in self._cache:
            ts, value = self._cache[key]
            if time.time() - ts < self._ttl:
                self._cache.move_to_end(key)
                self.hits += 1
                return value
            else:
                del self._cache[key]
        self.misses += 1
        return None

    def set(self, key: str, value: object) -> None:
        if key in self._cache:
            self._cache.move_to_end(key)
        self._cache[key] = (time.time(), value)
        while len(self._cache) > self._max_size:
            self._cache.popitem(last=False)

    def clear(self) -> None:
        self._cache.clear()
        self.hits = 0
        self.misses = 0


response_cache = TTLCache(
    max_size=settings.cache_max_size,
    ttl=settings.cache_ttl,
)


# ── Rate Limiter ─────────────────────────────────────────────────────


class RateLimiter:
    """Simple in-memory sliding-window rate limiter.

    Args:
        max_requests: Maximum requests per window.
        window_seconds: Window duration in seconds.
    """

    def __init__(self, max_requests: int = 60, window_seconds: int = 60) -> None:
        self._requests: dict[str, list[float]] = {}
        self._max = max_requests
        self._window = window_seconds

    def is_allowed(self, client_id: str) -> bool:
        now = time.time()
        if client_id not in self._requests:
            self._requests[client_id] = []

        # Clean old entries
        self._requests[client_id] = [
            t for t in self._requests[client_id] if now - t < self._window
        ]

        if len(self._requests[client_id]) >= self._max:
            return False

        self._requests[client_id].append(now)
        return True


rate_limiter = RateLimiter(
    max_requests=settings.rate_limit_per_minute,
    window_seconds=60,
)


# ── Lifespan ─────────────────────────────────────────────────────────


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        init_recommender()
    except FileNotFoundError as e:
        logger.warning("Starting in degraded mode (no checkpoint): %s", e)
    yield
    shutdown_recommender()


# ── App ──────────────────────────────────────────────────────────────

app = FastAPI(
    title=settings.app_name,
    version=__version__,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    description=(
        "GNN-based movie recommendation API with GAT/LightGCN/GraphSAGE models, "
        "FAISS retrieval, attention-based explainability, and cold start support."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Middleware ────────────────────────────────────────────────────────


@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    """Apply rate limiting to all endpoints."""
    client_ip = request.client.host if request.client else "unknown"
    if not rate_limiter.is_allowed(client_ip):
        return JSONResponse(
            status_code=429,
            content={"detail": "Rate limit exceeded. Try again later."},
        )
    response = await call_next(request)
    return response


# ── Auth Dependency ──────────────────────────────────────────────────


def verify_api_key(
    x_api_key: Optional[str] = Header(None, alias=settings.api_key_header),
) -> None:
    """Validate API key if authentication is enabled."""
    if not settings.api_key:
        return  # Auth disabled
    if x_api_key != settings.api_key:
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key",
        )


def require_recommender() -> RecommenderService:
    try:
        return get_recommender()
    except RuntimeError as exc:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Run: PYTHONPATH=. python backend/train.py",
        ) from exc


# ── Endpoints ────────────────────────────────────────────────────────


@app.get("/health", response_model=HealthResponse, tags=["meta"])
def health():
    """Health check endpoint with model and cache status."""
    try:
        svc = get_recommender()
        return HealthResponse(
            status="ok",
            model_loaded=True,
            num_users=svc.num_users,
            num_items=svc.num_items,
            embedding_dim=svc.embedding_dim,
            version=__version__,
        )
    except RuntimeError:
        return HealthResponse(
            status="degraded",
            model_loaded=False,
            num_users=0,
            num_items=0,
            embedding_dim=0,
            version=__version__,
        )


@app.get("/", tags=["meta"])
def root():
    """Root endpoint with API metadata."""
    return {
        "name": settings.app_name,
        "version": __version__,
        "docs": "/docs",
        "health": "/health",
        "cache_stats": {
            "hits": response_cache.hits,
            "misses": response_cache.misses,
        },
    }


@app.get("/recommend", response_model=RecommendResponse, tags=["recommendations"])
def recommend(
    user_id: int = Query(..., ge=1, description="MovieLens 100k user id (typically 1–943)"),
    top_k: int = Query(10, ge=1, le=50),
    lang: TitleLang = Query(
        TitleLang.en,
        description="Movie titles & explanations: en, ta (Tamil), or both",
    ),
    svc: RecommenderService = Depends(require_recommender),
    _auth: None = Depends(verify_api_key),
):
    """Get personalized movie recommendations for a user."""
    # Check cache
    cache_key = f"rec:{user_id}:{top_k}:{lang.value}"
    cached = response_cache.get(cache_key)
    if cached is not None:
        return cached

    lg = normalize_lang(lang.value)
    try:
        rows = svc.recommend(user_id, k=top_k, lang=lg)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    items = []
    for iid, en, ta, s, r in rows:
        disp, _ = format_movie_title(en, ta, lg)
        items.append(
            RecommendationItem(
                item_id=iid,
                title=disp,
                title_en=en,
                title_ta=ta,
                score=s,
                reason=r,
            )
        )
    result = RecommendResponse(user_id=user_id, lang=lang.value, recommendations=items)
    response_cache.set(cache_key, result)
    return result


@app.get("/items/{item_id}", response_model=ItemDetailResponse, tags=["items"])
def get_item(
    item_id: int,
    lang: TitleLang = Query(TitleLang.en),
    svc: RecommenderService = Depends(require_recommender),
    _auth: None = Depends(verify_api_key),
):
    """Get detailed information about a specific item."""
    lg = normalize_lang(lang.value)
    try:
        en, ta, genres_en, rdate = svc.item_catalog_row(item_id)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    disp, _ = format_movie_title(en, ta, lg)
    return ItemDetailResponse(
        item_id=item_id,
        title=disp,
        title_en=en,
        title_ta=ta,
        genres=format_genres(genres_en, lg),
        release_date=rdate,
        in_training_graph=svc.item_in_graph(item_id),
        lang=lang.value,
    )


@app.get("/items/{item_id}/similar", response_model=ItemSimilarResponse, tags=["items"])
def get_item_similar(
    item_id: int,
    top_k: int = Query(10, ge=1, le=50),
    lang: TitleLang = Query(TitleLang.en),
    svc: RecommenderService = Depends(require_recommender),
    _auth: None = Depends(verify_api_key),
):
    """Find items similar to a given item using FAISS embeddings."""
    lg = normalize_lang(lang.value)
    try:
        en, ta, genres_en, rdate = svc.item_catalog_row(item_id)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    try:
        rows = svc.similar_items(item_id, k=top_k)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    similar = []
    for oid, oen, ota, sc, gen in rows:
        odisp, _ = format_movie_title(oen, ota, lg)
        similar.append(
            SimilarMovieItem(
                item_id=oid,
                title=odisp,
                title_en=oen,
                title_ta=ota,
                score=sc,
                genres=format_genres(gen, lg),
            )
        )
    disp, _ = format_movie_title(en, ta, lg)
    return ItemSimilarResponse(
        item_id=item_id,
        title=disp,
        title_en=en,
        title_ta=ta,
        genres=format_genres(genres_en, lg),
        release_date=rdate,
        lang=lang.value,
        similar=similar,
    )


@app.get("/cold-start/recommend", tags=["cold-start"])
def cold_start_recommend(
    genres: str = Query(
        "",
        description="Comma-separated preferred genres (e.g., 'Action,Comedy')",
    ),
    top_k: int = Query(10, ge=1, le=50),
    svc: RecommenderService = Depends(require_recommender),
    _auth: None = Depends(verify_api_key),
):
    """Get recommendations for a new user (cold start).

    Uses genre preferences and popularity as signals when
    no interaction history is available.
    """
    genre_list = [g.strip() for g in genres.split(",") if g.strip()] if genres else None

    try:
        results = svc.cold_start_recommend(genre_list, k=top_k)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e

    return {
        "strategy": "genre_popularity" if genre_list else "popularity",
        "preferred_genres": genre_list or [],
        "recommendations": [
            {"item_id": iid, "reason": reason} for iid, reason in results
        ],
    }


@app.get("/metrics", tags=["meta"])
def get_metrics(
    _auth: None = Depends(verify_api_key),
):
    """Get API performance metrics (cache stats, etc.)."""
    return {
        "cache": {
            "hits": response_cache.hits,
            "misses": response_cache.misses,
            "hit_rate": (
                response_cache.hits / max(response_cache.hits + response_cache.misses, 1)
            ),
        },
        "config": {
            "cache_ttl": settings.cache_ttl,
            "cache_max_size": settings.cache_max_size,
            "rate_limit_per_minute": settings.rate_limit_per_minute,
            "faiss_index_type": settings.faiss_index_type,
            "model_type": settings.model_type,
        },
    }
