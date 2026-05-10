from __future__ import annotations

import hashlib

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .docstore import Chunk


def _chunk_id(doc_id: str, i: int, text: str) -> str:
    h = hashlib.sha256()
    h.update(doc_id.encode("utf-8"))
    h.update(b":")
    h.update(str(i).encode("utf-8"))
    h.update(b":")
    h.update(text.encode("utf-8"))
    return h.hexdigest()[:20]


def chunk_documents(
    docs: list[Document],
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )

    chunks: list[Chunk] = []
    for d in docs:
        doc_id = (d.metadata or {}).get("doc_id", "unknown")
        source = (d.metadata or {}).get("source", "unknown")
        split = splitter.split_documents([d])
        for i, sd in enumerate(split):
            text = sd.page_content
            metadata = dict(sd.metadata or {})
            metadata["chunk_index"] = i
            metadata["chunk_size"] = len(text)
            cid = _chunk_id(str(doc_id), i, text)
            chunks.append(
                Chunk(
                    chunk_id=cid,
                    doc_id=str(doc_id),
                    source=str(source),
                    text=text,
                    metadata=metadata,
                )
            )
    return chunks

