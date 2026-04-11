"""
FastAPI backend for the GNN Recommender system.

Features:
- Personalized recommendations via FAISS retrieval
- Item detail and similarity endpoints
- Attention-based explainability endpoint
- Cold start recommendations for new users
- Evaluation dashboard data endpoint
- In-memory LRU caching with configurable TTL
- API key authentication (optional)
- Rate limiting
- Comprehensive health checks
"""

from __future__ import annotations

import json
import logging
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend import __version__
from backend.config import settings
from backend.i18n import format_genres, format_movie_title, normalize_lang
from backend.schemas import (
    AttentionNeighbor,
    EvaluationDashboard,
    ExplainResponse,
    HealthResponse,
    ItemDetailResponse,
    ItemSimilarResponse,
    MetricPoint,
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
    """Simple in-memory LRU cache with time-to-live expiration."""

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
    """Simple in-memory sliding-window rate limiter."""

    def __init__(self, max_requests: int = 60, window_seconds: int = 60) -> None:
        self._requests: dict[str, list[float]] = {}
        self._max = max_requests
        self._window = window_seconds

    def is_allowed(self, client_id: str) -> bool:
        now = time.time()
        if client_id not in self._requests:
            self._requests[client_id] = []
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
        "GNN-based movie recommendation API with GAT/LightGCN/GraphSAGE/NGCF models, "
        "FAISS retrieval, attention-based explainability, evaluation dashboards, "
        "cold start support, caching, rate limiting, and bilingual output."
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
        return
    if x_api_key != settings.api_key:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


def require_recommender() -> RecommenderService:
    try:
        return get_recommender()
    except RuntimeError as exc:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Run: PYTHONPATH=. python backend/train.py",
        ) from exc


# ── Meta Endpoints ───────────────────────────────────────────────────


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
            model_type=settings.model_type,
            faiss_index_type=settings.faiss_index_type,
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


@app.get("/metrics", tags=["meta"])
def get_metrics(_auth: None = Depends(verify_api_key)):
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


# ── Recommendation Endpoints ────────────────────────────────────────


@app.get("/recommend", response_model=RecommendResponse, tags=["recommendations"])
def recommend(
    user_id: int = Query(..., ge=1, description="MovieLens 100k user id (typically 1–943)"),
    top_k: int = Query(10, ge=1, le=50),
    lang: TitleLang = Query(TitleLang.en),
    svc: RecommenderService = Depends(require_recommender),
    _auth: None = Depends(verify_api_key),
):
    """Get personalized movie recommendations for a user."""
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
        genres = svc._item_genres.get(iid, [])
        items.append(
            RecommendationItem(
                item_id=iid,
                title=disp,
                title_en=en,
                title_ta=ta,
                score=s,
                reason=r,
                genres=genres,
            )
        )
    result = RecommendResponse(user_id=user_id, lang=lang.value, recommendations=items)
    response_cache.set(cache_key, result)
    return result


# ── Explainability Endpoint ─────────────────────────────────────────


@app.get("/explain", response_model=ExplainResponse, tags=["explainability"])
def explain_recommendation(
    user_id: int = Query(..., ge=1, description="User ID"),
    item_id: int = Query(..., ge=1, description="Item ID to explain"),
    lang: TitleLang = Query(TitleLang.en),
    svc: RecommenderService = Depends(require_recommender),
    _auth: None = Depends(verify_api_key),
):
    """Get a structured explanation for why an item was recommended.

    Returns embedding-bridge movies, co-rater counts, and (for GAT models)
    attention-weight analysis showing which neighbors influenced the
    recommendation.
    """
    lg = normalize_lang(lang.value)

    if user_id not in svc._user_map:
        raise HTTPException(status_code=404, detail=f"Unknown user_id={user_id}")

    # Get explanation text
    explanation_text = svc.explain_recommendation(user_id, item_id, lang=lg)

    # Get item title
    title = svc._titles_en.get(item_id, f"Item {item_id}")

    # Build bridge movie data
    bridge_movies = []
    co_rater_count = 0
    if item_id in svc._item_map and svc._embeddings is not None and svc._df is not None:
        import torch
        import torch.nn.functional as F

        cand_emb = svc._embeddings[svc._item_map[item_id]]
        seen = svc._df[svc._df["user_id"] == user_id]["item_id"].values

        for oid in seen:
            if int(oid) == item_id or int(oid) not in svc._item_map:
                continue
            oe = svc._embeddings[svc._item_map[int(oid)]]
            a = F.normalize(cand_emb.unsqueeze(0), dim=1)
            b = F.normalize(oe.unsqueeze(0), dim=1)
            sim = float((a * b).sum().item())
            bridge_movies.append({
                "item_id": int(oid),
                "title": svc._titles_en.get(int(oid), "?"),
                "similarity": round(sim, 4),
                "genres": svc._item_genres.get(int(oid), []),
            })

        bridge_movies.sort(key=lambda x: x["similarity"], reverse=True)
        bridge_movies = bridge_movies[:5]  # Top 5 bridges

        if bridge_movies:
            co_rater_count = svc._co_rater_count(item_id, bridge_movies[0]["item_id"])

    # Attention data (GAT only — fail gracefully)
    user_attn_neighbors: list[AttentionNeighbor] = []
    item_attn_neighbors: list[AttentionNeighbor] = []
    shared_bridges: list[dict] = []

    try:
        from backend.attention_extractor import (
            extract_attention_weights,
            explain_with_attention,
        )
        # Reload model with attention support
        model = None
        try:
            from backend.models import create_model
            from backend.config import settings as _s
            from backend.graph_builder import build_graph as _bg
            num_nodes_re = svc.num_users + svc.num_items
            model = create_model(
                _s.model_type, num_nodes_re,
                emb_dim=_s.embedding_dim, hidden_dim=_s.hidden_dim,
                out_dim=_s.output_dim, num_heads=_s.num_heads,
                num_layers=_s.num_layers, dropout=_s.dropout,
            )
            import torch as _torch
            state = _torch.load(_s.model_path, map_location="cpu", weights_only=True)
            model.load_state_dict(state)
            model.eval()
        except Exception:
            model = None

        if model is not None and svc._edge_index is not None:
            # Build node labels: node_idx -> "User 5" or "Toy Story (1995)"
            inv_user = {v: k for k, v in svc._user_map.items()}
            inv_item = {v: k for k, v in svc._item_map.items()}
            node_labels = {}
            for idx, uid in inv_user.items():
                node_labels[idx] = f"User {uid}"
            for idx, iid in inv_item.items():
                node_labels[idx] = svc._titles_en.get(iid, f"Item {iid}")

            attention_edges = extract_attention_weights(model, svc._edge_index)
            user_node = svc._user_map.get(user_id)
            item_node = svc._item_map.get(item_id)

            if user_node is not None and item_node is not None:
                attn_explanation = explain_with_attention(
                    attention_edges, user_node, item_node,
                    node_labels=node_labels, top_k=5,
                )
                for n in attn_explanation.get("user_top_neighbors", []):
                    user_attn_neighbors.append(AttentionNeighbor(
                        node_id=n["node"], label=n["label"],
                        attention_weight=n["attention_weight"],
                    ))
                for n in attn_explanation.get("item_top_neighbors", []):
                    item_attn_neighbors.append(AttentionNeighbor(
                        node_id=n["node"], label=n["label"],
                        attention_weight=n["attention_weight"],
                    ))
                shared_bridges = attn_explanation.get("shared_neighbors", [])
    except Exception as attn_err:
        logger.debug("Attention extraction skipped: %s", attn_err)

    return ExplainResponse(
        user_id=user_id,
        item_id=item_id,
        title=title,
        explanation_text=explanation_text,
        bridge_movies=bridge_movies,
        co_rater_count=co_rater_count,
        user_attention_neighbors=user_attn_neighbors,
        item_attention_neighbors=item_attn_neighbors,
        shared_bridge_neighbors=shared_bridges,
    )


# ── Item Endpoints ──────────────────────────────────────────────────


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
                item_id=oid, title=odisp, title_en=oen, title_ta=ota,
                score=sc, genres=format_genres(gen, lg),
            )
        )
    disp, _ = format_movie_title(en, ta, lg)
    return ItemSimilarResponse(
        item_id=item_id, title=disp, title_en=en, title_ta=ta,
        genres=format_genres(genres_en, lg), release_date=rdate,
        lang=lang.value, similar=similar,
    )


# ── Cold Start Endpoint ─────────────────────────────────────────────


@app.get("/cold-start/recommend", tags=["cold-start"])
def cold_start_recommend(
    genres: str = Query("", description="Comma-separated preferred genres"),
    top_k: int = Query(10, ge=1, le=50),
    svc: RecommenderService = Depends(require_recommender),
    _auth: None = Depends(verify_api_key),
):
    """Get recommendations for a new user (cold start)."""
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


# ── Evaluation Dashboard Endpoint ───────────────────────────────────


@app.get("/evaluation/dashboard", response_model=EvaluationDashboard, tags=["evaluation"])
def evaluation_dashboard(
    _auth: None = Depends(verify_api_key),
):
    """Get evaluation results for the dashboard visualization.

    Reads from saved results files (run `python backend/evaluate.py` first).
    """
    results_file = settings.results_dir / "evaluation_results.json"
    if not results_file.is_file():
        raise HTTPException(
            status_code=404,
            detail="No evaluation results found. Run: PYTHONPATH=. python backend/evaluate.py"
        )

    raw = json.loads(results_file.read_text())
    models = list(raw.keys())
    metrics_list: list[MetricPoint] = []
    k_values_set: set[int] = set()
    best_model = ""
    best_ndcg = 0.0

    for model_name, metric_dicts in raw.items():
        for m in metric_dicts:
            # The JSON keys are like "Precision@5", "NDCG@10" etc.
            # Extract K from any key and normalize metric names.
            k = m.get("k", 0)
            precision = m.get("precision", 0)
            recall = m.get("recall", 0)
            ndcg = m.get("ndcg", 0)
            hit_rate = m.get("hit_rate", 0)
            mrr = m.get("mrr", 0)
            map_score = m.get("map", m.get("map_score", 0))

            # Parse "Metric@K" format keys
            for key, val in m.items():
                if "@" in key:
                    metric_name, k_str = key.rsplit("@", 1)
                    try:
                        k = int(k_str)
                    except ValueError:
                        continue
                    norm = metric_name.lower().replace(" ", "_")
                    if norm in ("precision", "prec"):
                        precision = val
                    elif norm in ("recall", "rec"):
                        recall = val
                    elif norm == "ndcg":
                        ndcg = val
                    elif norm in ("hitrate", "hit_rate"):
                        hit_rate = val
                    elif norm == "mrr":
                        mrr = val
                    elif norm in ("map", "map_score"):
                        map_score = val

            if k == 0:
                continue

            k_values_set.add(k)
            mp = MetricPoint(
                model=model_name,
                k=k,
                precision=precision or 0,
                recall=recall or 0,
                ndcg=ndcg or 0,
                hit_rate=hit_rate or 0,
                mrr=mrr or 0,
                map_score=map_score or 0,
            )
            metrics_list.append(mp)
            if k == 10 and mp.ndcg > best_ndcg:
                best_ndcg = mp.ndcg
                best_model = model_name

    return EvaluationDashboard(
        models=models,
        k_values=sorted(k_values_set),
        metrics=metrics_list,
        best_model=best_model,
        best_ndcg_at_10=best_ndcg,
    )


@app.get("/evaluation/ablation", tags=["evaluation"])
def ablation_results(_auth: None = Depends(verify_api_key)):
    """Get ablation study results for visualization."""
    ablation_dir = settings.results_dir / "ablation"
    if not ablation_dir.is_dir():
        raise HTTPException(
            status_code=404,
            detail="No ablation results found. Run: PYTHONPATH=. python backend/ablation.py"
        )

    summary_file = ablation_dir / "ablation_summary.json"
    if summary_file.is_file():
        return json.loads(summary_file.read_text())

    # Fallback: collect individual CSVs
    import pandas as pd
    results = {}
    for csv_file in ablation_dir.glob("ablation_*.csv"):
        dim = csv_file.stem.replace("ablation_", "")
        df = pd.read_csv(csv_file)
        results[dim] = df.to_dict(orient="records")

    return results
