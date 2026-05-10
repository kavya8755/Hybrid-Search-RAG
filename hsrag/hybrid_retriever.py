from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .pinecone_dense import DenseHit, PineconeDenseIndex
from .sparse_bm25 import LocalBM25Index, SparseHit


@dataclass(frozen=True)
class HybridHit:
    chunk_id: str
    score: float
    source: str | None
    doc_id: str | None
    metadata: dict[str, Any]
    explain: dict[str, Any]


def _rrf(rank: int, *, k: int = 60) -> float:
    return 1.0 / (k + rank)


def fuse_weighted_sum(
    dense: list[DenseHit],
    sparse: list[SparseHit],
    *,
    alpha: float,
) -> list[HybridHit]:
    """
    Weighted sum after per-list min-max normalization.

    alpha=1.0 -> dense only
    alpha=0.0 -> sparse only
    """

    def norm(scores: list[float]) -> list[float]:
        if not scores:
            return []
        lo, hi = min(scores), max(scores)
        if hi <= lo:
            return [1.0 for _ in scores]
        return [(s - lo) / (hi - lo) for s in scores]

    dense_norm = norm([h.score for h in dense])
    sparse_norm = norm([h.score for h in sparse])

    bucket: dict[str, dict[str, Any]] = {}
    for h, ns in zip(dense, dense_norm, strict=False):
        bucket.setdefault(h.chunk_id, {"dense": None, "sparse": None})
        bucket[h.chunk_id]["dense"] = (float(h.score), float(ns), h.metadata)

    for h, ns in zip(sparse, sparse_norm, strict=False):
        bucket.setdefault(h.chunk_id, {"dense": None, "sparse": None})
        bucket[h.chunk_id]["sparse"] = (float(h.score), float(ns), h.metadata)

    fused: list[HybridHit] = []
    for chunk_id, parts in bucket.items():
        d = parts["dense"]
        s = parts["sparse"]
        d_norm = d[1] if d else 0.0
        s_norm = s[1] if s else 0.0
        score = alpha * d_norm + (1.0 - alpha) * s_norm

        # Prefer dense metadata (it comes from Pinecone upserts), fall back to sparse meta.
        md = dict((d[2] if d else s[2]) or {})
        fused.append(
            HybridHit(
                chunk_id=chunk_id,
                score=float(score),
                source=md.get("source"),
                doc_id=md.get("doc_id"),
                metadata=md,
                explain={
                    "dense_raw": d[0] if d else None,
                    "dense_norm": d_norm,
                    "sparse_raw": s[0] if s else None,
                    "sparse_norm": s_norm,
                    "alpha": alpha,
                    "method": "weighted_sum_minmax",
                },
            )
        )

    fused.sort(key=lambda x: x.score, reverse=True)
    return fused


def fuse_rrf(dense: list[DenseHit], sparse: list[SparseHit], *, alpha: float) -> list[HybridHit]:
    """
    Reciprocal Rank Fusion variant with alpha-weighting.
    """
    dense_rank = {h.chunk_id: i + 1 for i, h in enumerate(dense)}
    sparse_rank = {h.chunk_id: i + 1 for i, h in enumerate(sparse)}
    all_ids = set(dense_rank) | set(sparse_rank)

    # For metadata
    d_meta = {h.chunk_id: h.metadata for h in dense}
    s_meta = {h.chunk_id: h.metadata for h in sparse}

    fused: list[HybridHit] = []
    for cid in all_ids:
        dr = dense_rank.get(cid)
        sr = sparse_rank.get(cid)
        d_rrf = _rrf(dr) if dr else 0.0
        s_rrf = _rrf(sr) if sr else 0.0
        score = alpha * d_rrf + (1.0 - alpha) * s_rrf
        md = dict((d_meta.get(cid) or s_meta.get(cid)) or {})
        fused.append(
            HybridHit(
                chunk_id=cid,
                score=float(score),
                source=md.get("source"),
                doc_id=md.get("doc_id"),
                metadata=md,
                explain={
                    "dense_rank": dr,
                    "sparse_rank": sr,
                    "dense_rrf": d_rrf,
                    "sparse_rrf": s_rrf,
                    "alpha": alpha,
                    "method": "rrf",
                },
            )
        )
    fused.sort(key=lambda x: x.score, reverse=True)
    return fused


class HybridRetriever:
    def __init__(
        self,
        *,
        dense: PineconeDenseIndex,
        sparse: LocalBM25Index,
        embeddings,
        namespace: str,
        top_k_dense: int,
        top_k_sparse: int,
        alpha: float,
        fusion: str = "weighted",
    ):
        self.dense = dense
        self.sparse = sparse
        self.embeddings = embeddings
        self.namespace = namespace
        self.top_k_dense = top_k_dense
        self.top_k_sparse = top_k_sparse
        self.alpha = alpha
        self.fusion = fusion

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 8,
        pinecone_filter: dict[str, Any] | None = None,
    ) -> list[HybridHit]:
        qv = self.embeddings.embed_query(query)
        dense_hits = self.dense.query(
            vector=qv,
            top_k=self.top_k_dense,
            namespace=self.namespace,
            filter=pinecone_filter,
        )
        sparse_hits = self.sparse.query(query, top_k=self.top_k_sparse)

        if self.fusion == "rrf":
            fused = fuse_rrf(dense_hits, sparse_hits, alpha=self.alpha)
        else:
            fused = fuse_weighted_sum(dense_hits, sparse_hits, alpha=self.alpha)

        return fused[:top_k]

