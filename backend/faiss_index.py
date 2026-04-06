import faiss
import numpy as np


class FaissIndex:
    def __init__(self, dim):
        self.index = faiss.IndexFlatIP(dim)

    def build(self, embeddings):
        emb = embeddings.detach().cpu().numpy().astype("float32")
        faiss.normalize_L2(emb)
        self.index.add(emb)

    def search(self, query, k=200):
        q = query.detach().cpu().numpy().astype("float32").reshape(1, -1)
        faiss.normalize_L2(q)
        scores, indices = self.index.search(q, k)
        return scores[0], indices[0]