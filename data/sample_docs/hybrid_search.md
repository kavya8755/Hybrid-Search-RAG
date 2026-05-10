# Hybrid Search (Dense + Sparse)

Hybrid search combines **dense retrieval** (vector similarity) and **sparse retrieval** (keyword-based methods like BM25).

## Why hybrid?

- Dense vectors are great at semantic similarity (synonyms, paraphrases).
- Sparse/BM25 is great at exact terms, identifiers, and rare keywords.
- Combining them improves recall and robustness across query types.

## Fusion

Two common fusion strategies:

1. **Weighted score fusion**: normalize scores within each retriever and compute \( \alpha \cdot s_{dense} + (1-\alpha)\cdot s_{sparse} \).
2. **Reciprocal Rank Fusion (RRF)**: convert ranks to scores \( 1/(k+r) \) and add/weight them.

