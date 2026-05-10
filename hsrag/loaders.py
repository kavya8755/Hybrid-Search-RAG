from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document


@dataclass(frozen=True)
class LoadedDoc:
    doc_id: str
    source: str
    document: Document


def stable_doc_id(source: str, content: str) -> str:
    h = hashlib.sha256()
    h.update(source.encode("utf-8"))
    h.update(b"\n")
    h.update(content.encode("utf-8"))
    return h.hexdigest()[:16]


def load_documents_from_path(source_path: Path) -> list[LoadedDoc]:
    if not source_path.exists():
        raise FileNotFoundError(str(source_path))

    files: list[Path] = []
    if source_path.is_dir():
        for p in sorted(source_path.rglob("*")):
            if p.is_file() and p.suffix.lower() in {".txt", ".md", ".pdf"}:
                files.append(p)
    else:
        files.append(source_path)

    loaded: list[LoadedDoc] = []
    for p in files:
        suffix = p.suffix.lower()
        if suffix in {".txt", ".md"}:
            loader = TextLoader(str(p), encoding="utf-8")
            docs = loader.load()
        elif suffix == ".pdf":
            loader = PyPDFLoader(str(p))
            docs = loader.load()
        else:
            continue

        for d in docs:
            text = d.page_content or ""
            src = str(p)
            doc_id = stable_doc_id(src, text)
            d.metadata = {**(d.metadata or {}), "source": src, "doc_id": doc_id}
            loaded.append(LoadedDoc(doc_id=doc_id, source=src, document=d))

    return loaded

