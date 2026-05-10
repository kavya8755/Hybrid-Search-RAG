from __future__ import annotations

from pathlib import Path
from typing import Iterable

from langchain_core.documents import Document

from .chunking import chunk_documents
from .config import Settings
from .docstore import Chunk, LocalChunkStore
from .embeddings import get_default_embeddings
from .loaders import load_documents_from_path
from .logging_utils import log_event
from .pinecone_dense import PineconeDenseIndex
from .sparse_bm25 import LocalBM25Index


def _chunks_to_pinecone_vectors(
    chunks: list[Chunk], embeddings, *, include_text_in_metadata: bool = True
) -> Iterable[tuple[str, list[float], dict]]:
    texts = [c.text for c in chunks]
    vecs = embeddings.embed_documents(texts)
    for c, v in zip(chunks, vecs, strict=True):
        md = dict(c.metadata or {})
        md.update({"doc_id": c.doc_id, "source": c.source})
        if include_text_in_metadata:
            md["text"] = c.text
        yield (c.chunk_id, v, md)


def ingest(
    *,
    settings: Settings,
    source: Path,
    namespace: str = "default",
) -> dict:
    settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
    chunks_path = settings.artifacts_dir / "chunks.jsonl"
    bm25_path = settings.artifacts_dir / "bm25.json"

    log_event("ingest_start", source=str(source), namespace=namespace)

    loaded = load_documents_from_path(source)
    docs: list[Document] = [ld.document for ld in loaded]
    chunks = chunk_documents(docs, chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap)

    # Persist chunks for inspection.
    store = LocalChunkStore(chunks_path)
    n_chunks = store.write(chunks)

    # Build sparse index.
    bm25 = LocalBM25Index(bm25_path)
    bm25.build(chunks)
    bm25.save()

    # Dense index in Pinecone.
    embeddings = get_default_embeddings()
    dense = PineconeDenseIndex(
        api_key=settings.pinecone_api_key,
        index_name=settings.pinecone_index,
        cloud=settings.pinecone_cloud,
        region=settings.pinecone_region,
        dimension=getattr(embeddings, "dim", 384),
        metric="cosine",
    )
    dense.ensure_index()
    dense.upsert(_chunks_to_pinecone_vectors(chunks, embeddings), namespace=namespace)

    log_event(
        "ingest_done",
        docs=len(docs),
        chunks=n_chunks,
        artifacts_dir=str(settings.artifacts_dir),
        pinecone_index=settings.pinecone_index,
        namespace=namespace,
    )
    return {"docs": len(docs), "chunks": n_chunks, "namespace": namespace}

