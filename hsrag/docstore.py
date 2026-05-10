from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    source: str
    text: str
    metadata: dict


class LocalChunkStore:
    """
    Stores chunks as JSONL so the learning project is inspectable and reproducible.
    """

    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, chunks: Iterable[Chunk]) -> int:
        n = 0
        with self.path.open("w", encoding="utf-8") as f:
            for c in chunks:
                f.write(
                    json.dumps(
                        {
                            "chunk_id": c.chunk_id,
                            "doc_id": c.doc_id,
                            "source": c.source,
                            "text": c.text,
                            "metadata": c.metadata,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                n += 1
        return n

    def read(self) -> list[Chunk]:
        if not self.path.exists():
            return []
        out: list[Chunk] = []
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                out.append(
                    Chunk(
                        chunk_id=obj["chunk_id"],
                        doc_id=obj["doc_id"],
                        source=obj["source"],
                        text=obj["text"],
                        metadata=obj.get("metadata", {}),
                    )
                )
        return out

