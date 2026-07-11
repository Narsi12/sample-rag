"""
Retrieval strategies, built entirely on top of db.vectorstore's two
primitives (similarity_search, keyword_search). Each mode answers "how do
we pick the best K chunks for a query" differently:

  - similarity: pure nearest-neighbor by cosine similarity. Fast and simple,
    but if a document repeats an idea several times, all top-K slots can end
    up near-duplicates of each other instead of covering the document.
  - mmr: trades some relevance for diversity, so the K results cover more
    distinct ground.
  - hybrid: fuses semantic search with keyword search via reciprocal rank
    fusion, so exact terms (names, IDs, numbers) that an embedding model can
    blur across similar-but-wrong text aren't lost.

`retrieve()` is the single entry point the LangGraph retrieve node (Stage 8)
will call — it dispatches on config.RETRIEVAL_MODE so callers never need to
know which specific function backs a given mode.
"""
from __future__ import annotations

import asyncpg

import config
from db import vectorstore
from embeddings.embedder import cosine_similarity, embed_query


async def similarity_retrieve(
    conn: asyncpg.Connection, query: str, top_k: int = config.TOP_K, document_id: int | None = None
) -> list[dict]:
    query_vector = embed_query(query)
    return await vectorstore.similarity_search(conn, query_vector, top_k=top_k, document_id=document_id)


async def mmr_retrieve(
    conn: asyncpg.Connection,
    query: str,
    top_k: int = config.TOP_K,
    fetch_k: int = config.MMR_FETCH_K,
    lambda_mult: float = config.MMR_LAMBDA,
    document_id: int | None = None,
) -> list[dict]:
    """Maximal Marginal Relevance: fetch a larger candidate pool (fetch_k),
    then greedily pick chunks that are individually relevant to the query
    but mutually dissimilar to what's already been picked. At each step:

        mmr_score(candidate) = lambda * relevance(candidate, query)
                                - (1 - lambda) * max(similarity(candidate, s) for s in selected)

    lambda_mult=1.0 reduces to plain similarity_retrieve (pure relevance,
    ignores diversity); lambda_mult=0.0 ignores the query entirely after the
    first pick (pure diversity)."""
    query_vector = embed_query(query)
    candidates = await vectorstore.similarity_search(conn, query_vector, top_k=fetch_k, document_id=document_id)
    if not candidates:
        return []

    selected: list[dict] = []
    remaining = list(candidates)
    while remaining and len(selected) < top_k:
        def mmr_score(candidate: dict) -> float:
            relevance = candidate["similarity"]
            diversity_penalty = (
                max(cosine_similarity(candidate["embedding"], s["embedding"]) for s in selected)
                if selected else 0.0
            )
            return lambda_mult * relevance - (1 - lambda_mult) * diversity_penalty

        best = max(remaining, key=mmr_score)
        selected.append(best)
        remaining.remove(best)
    return selected


async def hybrid_retrieve(
    conn: asyncpg.Connection,
    query: str,
    top_k: int = config.TOP_K,
    fetch_k: int = config.MMR_FETCH_K,
    rrf_k: int = 60,
    document_id: int | None = None,
) -> list[dict]:
    """Reciprocal Rank Fusion: run semantic search and keyword search
    independently, then combine by rank position rather than raw score
    (cosine similarity and ts_rank aren't on comparable scales, so summing
    them directly would be meaningless):

        score(chunk) = sum(1 / (rrf_k + rank)) across every result list it appears in

    A chunk ranked well in both lists outranks one that's #1 in only one
    list. rrf_k=60 is the constant from the original RRF paper — it damps
    the influence of rank 1 vs rank 2 so one list doesn't dominate."""
    query_vector = embed_query(query)
    semantic = await vectorstore.similarity_search(conn, query_vector, top_k=fetch_k, document_id=document_id)
    keyword = await vectorstore.keyword_search(conn, query, top_k=fetch_k, document_id=document_id)

    scores: dict[int, float] = {}
    rows: dict[int, dict] = {}
    for result_list in (semantic, keyword):
        for rank, row in enumerate(result_list):
            scores[row["id"]] = scores.get(row["id"], 0.0) + 1.0 / (rrf_k + rank + 1)
            rows[row["id"]] = row

    ranked_ids = sorted(scores, key=lambda i: scores[i], reverse=True)[:top_k]
    return [{**rows[chunk_id], "rrf_score": scores[chunk_id]} for chunk_id in ranked_ids]


async def retrieve(
    conn: asyncpg.Connection,
    query: str,
    mode: str = config.RETRIEVAL_MODE,
    top_k: int = config.TOP_K,
    document_id: int | None = None,
) -> list[dict]:
    if mode == "similarity":
        return await similarity_retrieve(conn, query, top_k=top_k, document_id=document_id)
    if mode == "mmr":
        return await mmr_retrieve(conn, query, top_k=top_k, document_id=document_id)
    if mode == "hybrid":
        return await hybrid_retrieve(conn, query, top_k=top_k, document_id=document_id)
    raise ValueError(f"Unknown retrieval mode: '{mode}' (expected 'similarity', 'mmr', or 'hybrid')")
