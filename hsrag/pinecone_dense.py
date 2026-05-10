from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from pinecone import Pinecone, ServerlessSpec


@dataclass(frozen=True)
class DenseHit:
    chunk_id: str
    score: float
    metadata: dict[str, Any]


class PineconeDenseIndex:
    def __init__(
        self,
        *,
        api_key: str,
        index_name: str,
        cloud: str,
        region: str,
        dimension: int,
        metric: str = "cosine",
    ):
        self.api_key = api_key
        self.index_name = index_name
        self.cloud = cloud
        self.region = region
        self.dimension = dimension
        self.metric = metric
        self.pc = Pinecone(api_key=api_key)

    def ensure_index(self) -> None:
        existing = {i["name"] for i in self.pc.list_indexes()}
        if self.index_name in existing:
            return
        self.pc.create_index(
            name=self.index_name,
            dimension=self.dimension,
            metric=self.metric,
            spec=ServerlessSpec(cloud=self.cloud, region=self.region),
        )

    def upsert(self, vectors: Iterable[tuple[str, list[float], dict[str, Any]]], *, namespace: str):
        idx = self.pc.Index(self.index_name)
        batch: list[tuple[str, list[float], dict[str, Any]]] = []
        for v in vectors:
            batch.append(v)
            if len(batch) >= 200:
                idx.upsert(vectors=batch, namespace=namespace)
                batch = []
        if batch:
            idx.upsert(vectors=batch, namespace=namespace)

    def query(
        self,
        *,
        vector: list[float],
        top_k: int,
        namespace: str,
        filter: dict[str, Any] | None = None,
    ) -> list[DenseHit]:
        idx = self.pc.Index(self.index_name)
        res = idx.query(
            vector=vector,
            top_k=top_k,
            namespace=namespace,
            include_metadata=True,
            filter=filter,
        )
        hits: list[DenseHit] = []
        for m in (res.get("matches") or []):
            hits.append(DenseHit(chunk_id=m["id"], score=float(m["score"]), metadata=m.get("metadata") or {}))
        return hits

