# RAG basics

Retrieval-Augmented Generation (RAG) answers questions by:

1. Retrieving relevant text chunks from a corpus.
2. Supplying those chunks as context to an LLM.
3. Generating an answer grounded in that context.

Key design points:

- **Chunking**: Too small loses context; too large dilutes relevance and increases cost.
- **Metadata**: Keep `source`, `doc_id`, tags, timestamps for filtering and citations.
- **Evaluation**: Track retrieval hit rate and answer correctness across a fixed eval set.

