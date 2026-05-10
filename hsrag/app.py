from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from .config import Settings, load_settings
from .embeddings import get_default_embeddings
from .hybrid_retriever import HybridRetriever
from .pinecone_dense import PineconeDenseIndex
from .rag import RAGPipeline
from .sparse_bm25 import LocalBM25Index


def build_retriever(settings: Settings, *, namespace: str = "default") -> HybridRetriever:
    embeddings = get_default_embeddings()
    dense = PineconeDenseIndex(
        api_key=settings.pinecone_api_key,
        index_name=settings.pinecone_index,
        cloud=settings.pinecone_cloud,
        region=settings.pinecone_region,
        dimension=getattr(embeddings, "dim", 384),
    )
    dense.ensure_index()

    bm25_path = settings.artifacts_dir / "bm25.json"
    sparse = LocalBM25Index(bm25_path)
    sparse.load()

    return HybridRetriever(
        dense=dense,
        sparse=sparse,
        embeddings=embeddings,
        namespace=namespace,
        top_k_dense=settings.top_k_dense,
        top_k_sparse=settings.top_k_sparse,
        alpha=settings.fusion_alpha,
        fusion="weighted",
    )


def build_rag(settings: Settings, *, namespace: str = "default") -> RAGPipeline:
    retriever = build_retriever(settings, namespace=namespace)
    return RAGPipeline(groq_api_key=settings.groq_api_key, groq_model=settings.groq_model, retriever=retriever)


def ensure_sample_data() -> Path:
    return Path("data") / "sample_docs"


def settings_dict(settings: Settings) -> dict:
    d = asdict(settings)
    d["artifacts_dir"] = str(settings.artifacts_dir)
    d["groq_api_key"] = "***"
    d["pinecone_api_key"] = "***"
    return d

