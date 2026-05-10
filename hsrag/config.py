from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    groq_api_key: str
    groq_model: str

    pinecone_api_key: str
    pinecone_index: str
    pinecone_cloud: str
    pinecone_region: str

    chunk_size: int
    chunk_overlap: int
    top_k_dense: int
    top_k_sparse: int
    fusion_alpha: float

    artifacts_dir: Path


def load_settings(artifacts_dir: str | Path = "artifacts") -> Settings:
    import os

    load_dotenv(override=False)

    def getenv_required(name: str) -> str:
        v = os.getenv(name)
        if not v:
            raise RuntimeError(f"Missing required env var: {name}")
        return v

    def getenv_int(name: str, default: int) -> int:
        v = os.getenv(name)
        return int(v) if v else default

    def getenv_float(name: str, default: float) -> float:
        v = os.getenv(name)
        return float(v) if v else default

    return Settings(
        groq_api_key=getenv_required("GROQ_API_KEY"),
        groq_model=os.getenv("GROQ_MODEL", "llama-3.1-70b-versatile"),
        pinecone_api_key=getenv_required("PINECONE_API_KEY"),
        pinecone_index=os.getenv("PINECONE_INDEX", "hsrag-learning"),
        pinecone_cloud=os.getenv("PINECONE_CLOUD", "aws"),
        pinecone_region=os.getenv("PINECONE_REGION", "us-east-1"),
        chunk_size=getenv_int("CHUNK_SIZE", 900),
        chunk_overlap=getenv_int("CHUNK_OVERLAP", 150),
        top_k_dense=getenv_int("TOP_K_DENSE", 6),
        top_k_sparse=getenv_int("TOP_K_SPARSE", 6),
        fusion_alpha=getenv_float("FUSION_ALPHA", 0.55),
        artifacts_dir=Path(artifacts_dir),
    )

