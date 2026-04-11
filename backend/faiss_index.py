"""
Enhanced FAISS index with support for multiple index types.

Supports:
- Flat (exact) inner-product search (default, best for small catalogs)
- IVF (Inverted File) for medium-scale approximate search
- HNSW (Hierarchical Navigable Small World) for large-scale search

All indices use L2-normalized vectors with inner product,
equivalent to cosine similarity search.
"""

from __future__ import annotations

import logging

import faiss
import numpy as np
import torch

logger = logging.getLogger(__name__)


class FaissIndex:
    """Configurable FAISS index for approximate nearest neighbor search.

    Args:
        dim: Dimensionality of the embedding vectors.
        index_type: "flat", "ivf", or "hnsw".
        nlist: Number of IVF clusters (only for index_type="ivf").
        nprobe: Number of clusters to search (only for index_type="ivf").
        m: HNSW connections per layer (only for index_type="hnsw").
        ef_construction: HNSW build quality (only for index_type="hnsw").
        ef_search: HNSW search quality (only for index_type="hnsw").
    """

    def __init__(
        self,
        dim: int,
        index_type: str = "flat",
        nlist: int = 100,
        nprobe: int = 10,
        m: int = 32,
        ef_construction: int = 200,
        ef_search: int = 64,
    ) -> None:
        self.dim = dim
        self.index_type = index_type.lower()
        self._index: faiss.Index | None = None
        self._nlist = nlist
        self._nprobe = nprobe
        self._m = m
        self._ef_construction = ef_construction
        self._ef_search = ef_search

    def build(self, embeddings: torch.Tensor | np.ndarray) -> None:
        """Build the FAISS index from embeddings.

        Embeddings are L2-normalized before indexing so that inner-product
        search is equivalent to cosine similarity.

        Args:
            embeddings: Tensor or array of shape ``(n, dim)``.
        """
        if isinstance(embeddings, torch.Tensor):
            emb = embeddings.detach().cpu().numpy().astype("float32")
        else:
            emb = embeddings.astype("float32")

        faiss.normalize_L2(emb)
        n = emb.shape[0]

        if self.index_type == "ivf":
            # IVF with flat quantizer
            actual_nlist = min(self._nlist, n // 10 + 1)
            quantizer = faiss.IndexFlatIP(self.dim)
            self._index = faiss.IndexIVFFlat(
                quantizer, self.dim, actual_nlist, faiss.METRIC_INNER_PRODUCT
            )
            self._index.train(emb)
            self._index.add(emb)
            self._index.nprobe = self._nprobe
            logger.info(
                "FAISS IVF index built: %d vectors, %d clusters, nprobe=%d",
                n, actual_nlist, self._nprobe,
            )

        elif self.index_type == "hnsw":
            # HNSW index
            self._index = faiss.IndexHNSWFlat(self.dim, self._m, faiss.METRIC_INNER_PRODUCT)
            self._index.hnsw.efConstruction = self._ef_construction
            self._index.hnsw.efSearch = self._ef_search
            self._index.add(emb)
            logger.info(
                "FAISS HNSW index built: %d vectors, M=%d, efC=%d, efS=%d",
                n, self._m, self._ef_construction, self._ef_search,
            )

        else:
            # Flat (exact) index
            self._index = faiss.IndexFlatIP(self.dim)
            self._index.add(emb)
            logger.info("FAISS Flat index built: %d vectors", n)

    def search(
        self,
        query: torch.Tensor | np.ndarray,
        k: int = 200,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Search for the k nearest neighbors.

        Args:
            query: Query vector(s). Shape ``(dim,)`` or ``(n_queries, dim)``.
            k: Number of neighbors to retrieve.

        Returns:
            Tuple of (scores, indices) arrays.
            scores: ``(n_queries, k)`` or ``(k,)`` similarity scores.
            indices: ``(n_queries, k)`` or ``(k,)`` neighbor indices.
        """
        if self._index is None:
            raise RuntimeError("Index not built. Call build() first.")

        if isinstance(query, torch.Tensor):
            q = query.detach().cpu().numpy().astype("float32")
        else:
            q = query.astype("float32")

        if q.ndim == 1:
            q = q.reshape(1, -1)
            squeeze = True
        else:
            squeeze = False

        faiss.normalize_L2(q)

        k = min(k, self._index.ntotal)
        scores, indices = self._index.search(q, k)

        if squeeze:
            return scores[0], indices[0]
        return scores, indices

    def batch_search(
        self,
        queries: torch.Tensor | np.ndarray,
        k: int = 200,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Batch search for multiple queries at once (more efficient).

        Args:
            queries: ``(n_queries, dim)`` query matrix.
            k: Number of neighbors per query.

        Returns:
            Tuple of (scores, indices) arrays, both ``(n_queries, k)``.
        """
        return self.search(queries, k=k)

    @property
    def size(self) -> int:
        """Number of vectors in the index."""
        return self._index.ntotal if self._index else 0

    def save(self, path: str) -> None:
        """Save the FAISS index to disk."""
        if self._index:
            faiss.write_index(self._index, path)

    def load(self, path: str) -> None:
        """Load a FAISS index from disk."""
        self._index = faiss.read_index(path)