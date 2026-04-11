from __future__ import annotations

import logging
from collections import Counter
from typing import Optional

import pandas as pd
import torch
import torch.nn.functional as F

from backend.config import settings
from backend.faiss_index import FaissIndex
from backend.graph_builder import build_graph
from backend.i18n import Lang, format_explanation, format_movie_title, normalize_lang
from backend.item_metadata import load_movielens_items
from backend.model import GNNRec

logger = logging.getLogger(__name__)


def _cosine_sim_1d(a: torch.Tensor, b: torch.Tensor) -> float:
    a = F.normalize(a.unsqueeze(0), dim=1, eps=1e-12)
    b = F.normalize(b.unsqueeze(0), dim=1, eps=1e-12)
    return float((a * b).sum().item())


class RecommenderService:
    """
    Loads the graph and model once, caches all node embeddings, and serves
    retrieval with an item-only FAISS index (no full-graph forward pass per request).

    Enhanced with:
    - Support for multiple model architectures (legacy GAT + new models)
    - Cold start recommendations via popularity + content features
    - Configurable FAISS index backend (flat/ivf/hnsw)
    """

    def __init__(self) -> None:
        self._loaded = False
        self._edge_index: Optional[torch.Tensor] = None
        self._user_map: dict[int, int] = {}
        self._item_map: dict[int, int] = {}
        self._df: Optional[pd.DataFrame] = None
        self._titles_en: dict[int, str] = {}
        self._titles_ta: dict[int, str] = {}
        self._item_genres: dict[int, list[str]] = {}
        self._release_date: dict[int, str] = {}
        self._embeddings: Optional[torch.Tensor] = None
        self._faiss: Optional[FaissIndex] = None
        self._ordered_item_ids: list[int] = []
        self._embedding_dim: int = 0
        self._item_raters: dict[int, set[int]] = {}  # item_id -> set of user_ids
        self._popularity_ranking: list[tuple[int, int]] = []

    @property
    def loaded(self) -> bool:
        return self._loaded

    @property
    def num_users(self) -> int:
        return len(self._user_map)

    @property
    def num_items(self) -> int:
        return len(self._item_map)

    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim

    def _load_item_catalog(self) -> None:
        (
            self._titles_en,
            self._titles_ta,
            self._item_genres,
            self._release_date,
        ) = load_movielens_items(
            settings.ml100k_dir,
            settings.bilingual_titles_path,
            settings.tamil_movies_path,
        )

    def load(self) -> None:
        """Load graph, model, compute embeddings, and build FAISS index."""
        if self._loaded:
            return

        path = settings.model_path
        if not path.is_file():
            raise FileNotFoundError(
                f"Model not found at {path}. Run training first: "
                "PYTHONPATH=. python backend/train.py"
            )

        logger.info("Loading graph and model (one-time)...")
        num_nodes, edge_index, user_map, item_map, df = build_graph()
        self._edge_index = edge_index
        self._user_map = user_map
        self._item_map = item_map
        self._df = df
        self._load_item_catalog()

        # Try loading with new model architecture, fallback to legacy
        model = None
        try:
            from backend.models import create_model
            model = create_model(
                settings.model_type,
                num_nodes,
                emb_dim=settings.embedding_dim,
                hidden_dim=settings.hidden_dim,
                out_dim=settings.output_dim,
                num_heads=settings.num_heads,
                num_layers=settings.num_layers,
                dropout=settings.dropout,
            )
            state = torch.load(path, map_location="cpu", weights_only=True)
            model.load_state_dict(state)
            logger.info("Loaded new-architecture model (%s)", settings.model_type)
        except (RuntimeError, TypeError, KeyError):
            logger.info("Falling back to legacy GNNRec model...")
            model = GNNRec(num_nodes)
            try:
                state = torch.load(path, map_location="cpu", weights_only=True)
            except TypeError:
                state = torch.load(path, map_location="cpu")
            model.load_state_dict(state)

        model.eval()

        with torch.no_grad():
            emb = model(edge_index)

        if torch.isnan(emb).any() or torch.isinf(emb).any():
            raise RuntimeError(
                "Model produced NaN/Inf embeddings. Delete the checkpoint and retrain: "
                "PYTHONPATH=. python backend/train.py"
            )

        self._embeddings = emb.detach()
        self._embedding_dim = int(emb.shape[1])

        ordered = sorted(self._item_map.keys(), key=lambda i: self._item_map[i])
        self._ordered_item_ids = ordered
        item_rows = torch.tensor(
            [self._item_map[i] for i in ordered], dtype=torch.long
        )
        item_emb = self._embeddings[item_rows]

        # Build configurable FAISS index
        self._faiss = FaissIndex(
            self._embedding_dim,
            index_type=settings.faiss_index_type,
            nlist=settings.faiss_nlist,
            nprobe=settings.faiss_nprobe,
            m=settings.faiss_m,
            ef_construction=settings.faiss_ef_construction,
            ef_search=settings.faiss_ef_search,
        )
        self._faiss.build(item_emb)

        # Pre-compute item -> rater sets for fast co-rater lookups
        self._item_raters = {}
        for _, row in self._df.iterrows():
            iid = int(row["item_id"])
            uid = int(row["user_id"])
            if iid not in self._item_raters:
                self._item_raters[iid] = set()
            self._item_raters[iid].add(uid)

        # Build popularity ranking for cold start (cast numpy ints to Python int)
        counts = Counter(int(x) for x in self._df["item_id"].values)
        self._popularity_ranking = counts.most_common()

        self._loaded = True
        logger.info(
            "Recommender ready: %d users, %d items, dim=%d, faiss=%s",
            self.num_users,
            self.num_items,
            self._embedding_dim,
            settings.faiss_index_type,
        )

    @staticmethod
    def _as_lang(lang: str | Lang) -> Lang:
        return normalize_lang(lang) if isinstance(lang, str) else lang

    def item_in_graph(self, item_id: int) -> bool:
        return item_id in self._item_map

    def item_catalog_row(
        self, item_id: int
    ) -> tuple[str, str | None, list[str], str]:
        if item_id not in self._titles_en:
            raise ValueError(f"Unknown item_id={item_id}")
        en = self._titles_en[item_id]
        ta = self._titles_ta.get(item_id)
        genres = self._item_genres.get(item_id, [])
        rdate = self._release_date.get(item_id, "")
        return en, ta, genres, rdate

    def similar_items(
        self, item_id: int, k: int = 10
    ) -> list[tuple[int, str, str | None, float, list[str]]]:
        if not self._loaded or self._embeddings is None or self._faiss is None:
            raise RuntimeError("RecommenderService.load() must be called first")
        if item_id not in self._item_map:
            raise ValueError(f"Unknown item_id={item_id} (not in training graph)")

        node_idx = self._item_map[item_id]
        query = self._embeddings[node_idx]

        # Fetch k+1 to account for self-match filtering
        fetch_k = min(k + 1, len(self._ordered_item_ids))
        scores, indices = self._faiss.search(query, k=fetch_k)

        out: list[tuple[int, str, str | None, float, list[str]]] = []
        for score, faiss_row in zip(scores, indices):
            if faiss_row < 0:
                continue
            other_id = self._ordered_item_ids[int(faiss_row)]
            if other_id == item_id:
                continue
            en = self._titles_en.get(other_id, "Unknown")
            ta = self._titles_ta.get(other_id)
            out.append(
                (other_id, en, ta, float(score), list(self._item_genres.get(other_id, [])))
            )
            if len(out) >= k:
                break
        return out

    def _co_rater_count(self, item_a: int, item_b: int) -> int:
        if self._df is None:
            raise RuntimeError("RecommenderService.load() must be called first")
        users_a = self._item_raters.get(item_a, set())
        users_b = self._item_raters.get(item_b, set())
        return len(users_a & users_b)

    def _neighbor_users_for_item(self, item_id: int, k: int = 2) -> list[tuple[int, float]]:
        if self._embeddings is None or self._df is None:
            raise RuntimeError("RecommenderService.load() must be called first")
        raters = self._item_raters.get(item_id, set())
        if len(raters) == 0:
            return []
        item_emb = self._embeddings[self._item_map[item_id]]
        scored: list[tuple[int, float]] = []
        for uid in raters:
            if uid not in self._user_map:
                continue
            ue = self._embeddings[self._user_map[uid]]
            scored.append((int(uid), _cosine_sim_1d(item_emb, ue)))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]

    def _movie_label(self, item_id: int, lang: Lang) -> str:
        en = self._titles_en.get(item_id, "?")
        ta = self._titles_ta.get(item_id)
        display, _ = format_movie_title(en, ta, lang)
        return display

    def explain_recommendation(self, user_id: int, item_id: int, lang: str | Lang = "en") -> str:
        if self._embeddings is None or self._df is None:
            raise RuntimeError("RecommenderService.load() must be called first")
        lg = self._as_lang(lang)

        if item_id not in self._item_map:
            if lg == "ta":
                return "இந்த தலைப்பு பயிற்சி வரைபடத்தில் இல்லை; எம்பெடிங் விளக்கம் இல்லை."
            return "This title is new to the training graph; no embedding-based bridge available."

        cand_emb = self._embeddings[self._item_map[item_id]]
        seen = self._df[self._df["user_id"] == user_id]["item_id"].values

        bridge: list[tuple[float, int, str]] = []
        for oid in seen:
            if oid == item_id or oid not in self._item_map:
                continue
            oe = self._embeddings[self._item_map[oid]]
            bridge.append((_cosine_sim_1d(cand_emb, oe), int(oid), self._titles_en.get(oid, "?")))

        bridge.sort(key=lambda x: x[0], reverse=True)
        top_movies = bridge[:2]

        bridge_labels = [self._movie_label(oid, lg) for _, oid, _ in top_movies]
        anchor_label = self._movie_label(top_movies[0][1], lg) if top_movies else ""

        nu = self._neighbor_users_for_item(item_id, k=2)
        nu_bits = []
        for uid, sim in nu:
            if lg == "ta":
                nu_bits.append(f"பயனர் {uid} (சீரமைப்பு {sim:.2f})")
            else:
                nu_bits.append(f"user {uid} (embedding alignment {sim:.2f})")

        co = 0
        if top_movies:
            co = self._co_rater_count(item_id, top_movies[0][1])

        return format_explanation(lg, bridge_labels, co, anchor_label, nu_bits)

    def recommend(
        self, user_id: int, k: int | None = None, lang: str | Lang = "en"
    ) -> list[tuple[int, str, str | None, float, str]]:
        if not self._loaded or self._embeddings is None or self._faiss is None or self._df is None:
            raise RuntimeError("RecommenderService.load() must be called first")

        if user_id not in self._user_map:
            raise ValueError(f"Unknown user_id={user_id}")

        lg = self._as_lang(lang)
        top_k = k if k is not None else settings.default_top_k
        user_idx = self._user_map[user_id]
        user_emb = self._embeddings[user_idx]

        seen = set(self._df[self._df["user_id"] == user_id]["item_id"].values)

        # Fetch extra to account for filtering out seen items
        fetch_k = min(top_k + len(seen) + 1, len(self._ordered_item_ids))
        scores, indices = self._faiss.search(user_emb, k=fetch_k)

        out: list[tuple[int, str, str | None, float, str]] = []
        for score, faiss_row in zip(scores, indices):
            if faiss_row < 0:
                continue
            iid = self._ordered_item_ids[int(faiss_row)]
            if iid in seen:
                continue
            en = self._titles_en.get(iid, "Unknown")
            ta = self._titles_ta.get(iid)
            reason = self.explain_recommendation(user_id, iid, lg)
            out.append((iid, en, ta, float(score), reason))
            if len(out) >= top_k:
                break

        return out

    def cold_start_recommend(
        self,
        preferred_genres: list[str] | None = None,
        k: int = 10,
    ) -> list[tuple[int, str]]:
        """Recommend items for a new user (cold start).

        Uses popularity ranking, optionally filtered by genre preferences.

        Args:
            preferred_genres: Optional list of genre preferences.
            k: Number of items to recommend.

        Returns:
            List of (item_id, reason) tuples.
        """
        if not self._loaded:
            raise RuntimeError("RecommenderService.load() must be called first")

        if not preferred_genres:
            results = []
            for iid, count in self._popularity_ranking:
                en = self._titles_en.get(int(iid), "Unknown")
                results.append((
                    int(iid),
                    f"Popular choice: '{en}' ({count} interactions in training data).",
                ))
                if len(results) >= k:
                    break
            return results

        # Genre-weighted popularity
        import numpy as np
        preferred = set(g.lower() for g in preferred_genres)
        scored = []
        for iid, count in self._popularity_ranking:
            genres = self._item_genres.get(iid, [])
            overlap = len(set(g.lower() for g in genres) & preferred)
            score = overlap * np.log1p(count) + 0.01 * np.log1p(count)
            scored.append((iid, score, count))

        scored.sort(key=lambda x: x[1], reverse=True)
        results = []
        for iid, score, count in scored[:k]:
            iid = int(iid)
            en = self._titles_en.get(iid, "Unknown")
            genres = self._item_genres.get(iid, [])
            matched = [g for g in genres if g.lower() in preferred]
            if matched:
                reason = (
                    f"'{en}' — matches genres ({', '.join(matched)}) "
                    f"and has {int(count)} interactions."
                )
            else:
                reason = f"'{en}' — popular ({int(count)} interactions)."
            results.append((iid, reason))

        return results

    def clear(self) -> None:
        self._loaded = False
        self._edge_index = None
        self._user_map = {}
        self._item_map = {}
        self._df = None
        self._titles_en = {}
        self._titles_ta = {}
        self._item_genres = {}
        self._release_date = {}
        self._embeddings = None
        self._faiss = None
        self._ordered_item_ids = []
        self._embedding_dim = 0
        self._item_raters = {}
        self._popularity_ranking = []


_service: Optional[RecommenderService] = None


def init_recommender() -> RecommenderService:
    global _service
    svc = RecommenderService()
    svc.load()
    _service = svc
    return _service


def get_recommender() -> RecommenderService:
    if _service is None or not _service.loaded:
        raise RuntimeError("Recommender not initialized")
    return _service


def shutdown_recommender() -> None:
    global _service
    if _service is not None:
        _service.clear()
    _service = None
