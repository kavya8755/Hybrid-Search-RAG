from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

from .docstore import Chunk


_token_re = re.compile(r"[A-Za-z0-9_]+")


def simple_tokenize(text: str) -> list[str]:
    return [t.lower() for t in _token_re.findall(text)]


@dataclass(frozen=True)
class SparseHit:
    chunk_id: str
    score: float
    metadata: dict[str, Any]


class LocalBM25Index:
    """
    A local sparse index for learning hybrid retrieval.
    Stores chunk_ids, tokenized corpus, and minimal metadata to keep queries fast.
    """

    def __init__(self, index_path: Path):
        self.index_path = index_path
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self._bm25: BM25Okapi | None = None
        self._chunk_ids: list[str] = []
        self._metas: list[dict[str, Any]] = []

    def build(self, chunks: list[Chunk]) -> None:
        tokenized = [simple_tokenize(c.text) for c in chunks]
        self._bm25 = BM25Okapi(tokenized)
        self._chunk_ids = [c.chunk_id for c in chunks]
        self._metas = [
            {
                "doc_id": c.doc_id,
                "source": c.source,
                "text": c.text,
                **(c.metadata or {}),
            }
            for c in chunks
        ]

    def save(self) -> None:
        if self._bm25 is None:
            raise RuntimeError("BM25 not built")
        payload = {
            "chunk_ids": self._chunk_ids,
            "metas": self._metas,
            # Store tokenized corpus so BM25 can be reconstructed deterministically.
            "tokenized_corpus": self._bm25.corpus,
        }
        self.index_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    def load(self) -> None:
        if not self.index_path.exists():
            raise FileNotFoundError(str(self.index_path))
        payload = json.loads(self.index_path.read_text(encoding="utf-8"))
        tokenized = payload["tokenized_corpus"]
        self._bm25 = BM25Okapi(tokenized)
        self._chunk_ids = list(payload["chunk_ids"])
        self._metas = list(payload["metas"])

    def query(self, query: str, *, top_k: int) -> list[SparseHit]:
        if self._bm25 is None:
            raise RuntimeError("BM25 not loaded/built")
        qtok = simple_tokenize(query)
        scores = self._bm25.get_scores(qtok)
        # scores is numpy array-like
        scored = list(enumerate(float(s) for s in scores))
        scored.sort(key=lambda x: x[1], reverse=True)
        hits: list[SparseHit] = []
        for i, s in scored[: max(top_k, 1)]:
            # BM25 can yield negative-ish values with certain configs; clamp for fusion sanity.
            s2 = max(0.0, float(s))
            # Optional: compress extreme values a bit (log1p) to make fusion less brittle.
            s2 = math.log1p(s2)
            hits.append(SparseHit(chunk_id=self._chunk_ids[i], score=s2, metadata=self._metas[i]))
        return hits

