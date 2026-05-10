# Hybrid Search RAG (LangChain + Pinecone + Groq)

Learning project that demonstrates **Hybrid Search RAG**:

- **Dense retrieval** with **Pinecone** (embeddings vectors)
- **Sparse retrieval** with **BM25** (keyword matching)
- **Fusion** (weighted + reciprocal rank fusion)
- **Metadata filtering**
- **RAG answer synthesis** with **Groq** LLM via `langchain-groq`
- A small **evaluation harness** (retrieval + answer checks)

## 1) Setup

### Prereqs

- Python 3.10+
- A Pinecone account + API key
- A Groq API key

### Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e .
```

### Configure environment

Create a `.env` file:

```bash
cp .env.example .env
```

Edit `.env`:

- `GROQ_API_KEY`
- `PINECONE_API_KEY`
- `PINECONE_INDEX` (name to create/use)
- `PINECONE_CLOUD` and `PINECONE_REGION`

## 2) Quickstart

### (A) Ingest sample docs

```bash
hsrag ingest --source data/sample_docs
```

### (B) Ask questions (hybrid retrieval + RAG)

```bash
hsrag chat
```

or single-shot:

```bash
hsrag ask "What is hybrid search and why use it?"
```

### (C) Run a tiny eval

```bash
hsrag eval --set data/eval/eval_set.jsonl
```

## 3) What you’ll learn (corner concepts)

- **Chunking trade-offs**: chunk size/overlap; semantic vs fixed splits
- **Embedding model selection**: dimension, cost, latency (and how it affects Pinecone index)
- **Hybrid retrieval**: BM25 vs dense, when each wins, and how to fuse
- **Reranking** (optional): LLM-based rerank stub included
- **Metadata**: source, doc_id, chunk_id; filtering queries by tags
- **Prompting**: citation-friendly answers, refusal behavior, system vs user prompts
- **Evaluation**: retrieval hit-rate, groundedness checks, regression tests
- **Observability**: structured logging and saved runs

## 4) Notes

- This is intentionally a “learning repo”, so code favors clarity and traceability over micro-optimizations.
- Pinecone is used as the dense vector DB; sparse BM25 runs locally for learning purposes.

