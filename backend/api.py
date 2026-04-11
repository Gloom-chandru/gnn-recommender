from contextlib import asynccontextmanager
import logging

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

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


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        init_recommender()
    except FileNotFoundError as e:
        logger.warning("Starting in degraded mode (no checkpoint): %s", e)
    yield
    shutdown_recommender()


app = FastAPI(
    title=settings.app_name,
    version=__version__,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def require_recommender() -> RecommenderService:
    try:
        return get_recommender()
    except RuntimeError as exc:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Run: PYTHONPATH=. python backend/train.py",
        ) from exc


@app.get("/health", response_model=HealthResponse, tags=["meta"])
def health():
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
    return {
        "name": settings.app_name,
        "version": __version__,
        "docs": "/docs",
        "health": "/health",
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
):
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
    return RecommendResponse(user_id=user_id, lang=lang.value, recommendations=items)


@app.get("/items/{item_id}", response_model=ItemDetailResponse, tags=["items"])
def get_item(
    item_id: int,
    lang: TitleLang = Query(TitleLang.en),
    svc: RecommenderService = Depends(require_recommender),
):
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
):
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
