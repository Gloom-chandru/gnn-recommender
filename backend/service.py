from __future__ import annotations

import logging
from typing import Optional

import pandas as pd
import torch

from backend.config import settings
from backend.explain import explain_recommendation
from backend.faiss_index import FaissIndex
from backend.graph_builder import build_graph
from backend.model import GNNRec

logger = logging.getLogger(__name__)


class RecommenderService:
    """
    Loads the graph and model once, caches all node embeddings, and serves
    retrieval with an item-only FAISS index (no full-graph forward pass per request).
    """

    def __init__(self) -> None:
        self._loaded = False
        self._edge_index: Optional[torch.Tensor] = None
        self._user_map: dict[int, int] = {}
        self._item_map: dict[int, int] = {}
        self._df: Optional[pd.DataFrame] = None
        self._titles: dict[int, str] = {}
        self._embeddings: Optional[torch.Tensor] = None
        self._faiss: Optional[FaissIndex] = None
        self._ordered_item_ids: list[int] = []
        self._embedding_dim: int = 0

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

    def _load_titles(self) -> None:
        item_path = settings.ml100k_dir / "u.item"
        df = pd.read_csv(item_path, sep="|", encoding="latin-1", header=None)
        df.columns = ["item_id", "title"] + [f"col{i}" for i in range(22)]
        self._titles = dict(zip(df["item_id"], df["title"]))

    def load(self) -> None:
        if self._loaded:
            return

        path = settings.model_path
        if not path.is_file():
            raise FileNotFoundError(
                f"Model not found at {path}. Run training first: "
                "PYTHONPATH=. python backend/train.py"
            )

        logger.info("Loading graph and model (one-time)...")
        _, edge_index, user_map, item_map, df = build_graph()
        self._edge_index = edge_index
        self._user_map = user_map
        self._item_map = item_map
        self._df = df
        self._load_titles()

        num_nodes = len(user_map) + len(item_map)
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

        self._faiss = FaissIndex(self._embedding_dim)
        self._faiss.build(item_emb)
        self._loaded = True
        logger.info(
            "Recommender ready: %d users, %d items, dim=%d",
            self.num_users,
            self.num_items,
            self._embedding_dim,
        )

    def recommend(self, user_id: int, k: int | None = None) -> list[tuple[int, str, float, str]]:
        if not self._loaded or self._embeddings is None or self._faiss is None or self._df is None:
            raise RuntimeError("RecommenderService.load() must be called first")

        if user_id not in self._user_map:
            raise ValueError(f"Unknown user_id={user_id}")

        top_k = k if k is not None else settings.default_top_k
        user_idx = self._user_map[user_id]
        user_emb = self._embeddings[user_idx]

        seen = set(self._df[self._df["user_id"] == user_id]["item_id"].values)

        # Rank all indexed items. A small prefetch (e.g. 200) often yields zero results
        # after removing "seen" movies: the nearest neighbors are usually items the user
        # already rated highly. ML-100k scale keeps full FlatIP cheap.
        n_items = len(self._ordered_item_ids)
        scores, indices = self._faiss.search(user_emb, k=n_items)

        out: list[tuple[int, str, float, str]] = []
        for score, faiss_row in zip(scores, indices):
            if faiss_row < 0:
                continue
            item_id = self._ordered_item_ids[int(faiss_row)]
            if item_id in seen:
                continue
            title = self._titles.get(item_id, "Unknown")
            reason = explain_recommendation(user_id, item_id)
            out.append((item_id, title, float(score), reason))
            if len(out) >= top_k:
                break

        return out

    def clear(self) -> None:
        self._loaded = False
        self._edge_index = None
        self._user_map = {}
        self._item_map = {}
        self._df = None
        self._titles = {}
        self._embeddings = None
        self._faiss = None
        self._ordered_item_ids = []
        self._embedding_dim = 0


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
