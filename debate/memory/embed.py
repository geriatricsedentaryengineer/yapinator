"""Dense embeddings + an in-RAM vector index (exact cosine; sub-ms for <100k memories)."""
from __future__ import annotations

import threading

import numpy as np


class Embedder:
    def __init__(self, model_name: str, device: str = "cpu") -> None:
        from sentence_transformers import SentenceTransformer  # required dependency
        self.model = SentenceTransformer(model_name, device=device)
        self.dim = int(self.model.get_sentence_embedding_dimension())
        n = model_name.lower()
        self.query_prefix = ("Represent this sentence for searching relevant passages: "
                             if ("bge" in n and "-en" in n) else "")
        self._lock = threading.Lock()  # SentenceTransformer is not re-entrant across threads

    def encode(self, texts: list[str], query: bool = False) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        if query and self.query_prefix:
            texts = [self.query_prefix + t for t in texts]
        with self._lock:
            v = self.model.encode(texts, batch_size=32, normalize_embeddings=True,
                                  convert_to_numpy=True, show_progress_bar=False)
        return v.astype(np.float32)


class VectorIndex:
    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.mat = np.zeros((256, dim), dtype=np.float32)
        self.ids: list[int] = []

    def __len__(self) -> int:
        return len(self.ids)

    def add(self, id_: int, v: np.ndarray) -> None:
        n = len(self.ids)
        if n == self.mat.shape[0]:
            self.mat = np.vstack([self.mat, np.zeros_like(self.mat)])
        self.mat[n] = v
        self.ids.append(id_)

    def sims(self, q: np.ndarray) -> np.ndarray:
        return self.mat[: len(self.ids)] @ q
