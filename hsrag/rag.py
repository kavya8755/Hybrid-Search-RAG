from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from .hybrid_retriever import HybridHit, HybridRetriever


SYSTEM_PROMPT = """You are a helpful RAG assistant.

Rules:
- Answer using ONLY the provided context. If context is insufficient, say so and ask a clarifying question.
- Provide short citations as [source] using the chunk metadata 'source' when available.
- If the user asks for code, prefer minimal runnable snippets.
"""


def _format_context(hits: list[HybridHit]) -> str:
    lines: list[str] = []
    for i, h in enumerate(hits, start=1):
        src = h.metadata.get("source") or h.source or "unknown"
        doc_id = h.metadata.get("doc_id") or h.doc_id or "unknown"
        lines.append(f"### Chunk {i}\nsource: {src}\ndoc_id: {doc_id}\n\n{h.metadata.get('text','')}")
    return "\n\n".join(lines)


@dataclass(frozen=True)
class RAGResult:
    answer: str
    hits: list[HybridHit]
    model: str


class RAGPipeline:
    def __init__(self, *, groq_api_key: str, groq_model: str, retriever: HybridRetriever):
        self.retriever = retriever
        self.llm = ChatGroq(api_key=groq_api_key, model=groq_model, temperature=0.2)
        self.model = groq_model

    def answer(self, question: str, *, top_k: int = 8, pinecone_filter: dict[str, Any] | None = None) -> RAGResult:
        hits = self.retriever.retrieve(question, top_k=top_k, pinecone_filter=pinecone_filter)

        # We store chunk text in Pinecone metadata as 'text' during upsert.
        # For sparse-only hits, metadata may not contain text; in this learning repo, we upsert all chunks,
        # so metadata should be present.
        context = _format_context(hits)

        msgs = [
            SystemMessage(content=SYSTEM_PROMPT),
            SystemMessage(
                content="Context:\n"
                + context
                + "\n\nWhen citing, use the 'source' field (e.g. [data/sample_docs/foo.md])."
            ),
            HumanMessage(content=question),
        ]
        out = self.llm.invoke(msgs)
        if isinstance(out, AIMessage):
            text = out.content
        else:
            text = str(out)
        return RAGResult(answer=text, hits=hits, model=self.model)

