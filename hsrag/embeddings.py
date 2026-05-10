from __future__ import annotations

from typing import Sequence

from langchain_core.embeddings import Embeddings


class HashEmbeddings(Embeddings):
    """
    A deterministic, local, zero-dependency fallback embedding model.

    It exists to keep the learning project runnable even before you pick a real embedding model.
    For quality RAG, replace this with a proper embedding provider and update Pinecone index dimension.
    """

    def __init__(self, dim: int = 384):
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        import hashlib
        import math

        h = hashlib.sha256(text.encode("utf-8")).digest()
        # Expand hash bytes deterministically to dim floats.
        out: list[float] = []
        seed = h
        while len(out) < self.dim:
            seed = hashlib.sha256(seed).digest()
            for b in seed:
                out.append((b / 255.0) * 2.0 - 1.0)
                if len(out) >= self.dim:
                    break
        # L2 normalize
        norm = math.sqrt(sum(x * x for x in out)) or 1.0
        return [x / norm for x in out]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def get_default_embeddings() -> Embeddings:
    return HashEmbeddings(dim=384)

