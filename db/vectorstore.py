"""
Thin data-access layer over `documents` / `document_chunks`. Nothing here
knows about chunking strategies or embedding models — it just persists
whatever (text, metadata, vector) tuples it's given and answers two kinds
of query: nearest-neighbor by vector, and full-text rank by keyword. Stage
5's retriever builds similarity/MMR/hybrid search on top of these two
primitives.
"""
from __future__ import annotations

import asyncpg

from ingest.chunking import Chunk


async def insert_document(
    conn: asyncpg.Connection, filename: str, file_type: str, storage_path: str, metadata: dict
) -> int:
    row = await conn.fetchrow(
        """
        INSERT INTO documents (filename, file_type, storage_path, metadata)
        VALUES ($1, $2, $3, $4)
        RETURNING id
        """,
        filename, file_type, storage_path, metadata,
    )
    return row["id"]


async def insert_chunks(
    conn: asyncpg.Connection, document_id: int, chunks: list[Chunk], embeddings: list[list[float]]
) -> None:
    if len(chunks) != len(embeddings):
        raise ValueError(f"chunk/embedding count mismatch: {len(chunks)} chunks vs {len(embeddings)} embeddings")
    await conn.executemany(
        """
        INSERT INTO document_chunks (document_id, chunk_index, chunk_text, metadata, embedding)
        VALUES ($1, $2, $3, $4, $5)
        """,
        [
            (document_id, i, chunk.text, chunk.metadata, embedding)
            for i, (chunk, embedding) in enumerate(zip(chunks, embeddings))
        ],
    )


async def similarity_search(
    conn: asyncpg.Connection, query_embedding: list[float], top_k: int = 5, document_id: int | None = None
) -> list[dict]:
    """Nearest-neighbor search via pgvector's cosine distance operator `<=>`
    — the HNSW index built in db/models.py accelerates exactly this
    operator, so this stays fast without scanning every row. Returns
    similarity (1 - distance) so callers work with the same 1.0=identical
    convention as embeddings.embedder.cosine_similarity()."""
    where = "WHERE document_id = $3" if document_id is not None else ""
    args = [query_embedding, top_k] + ([document_id] if document_id is not None else [])
    rows = await conn.fetch(
        f"""
        SELECT id, document_id, chunk_index, chunk_text, metadata, embedding,
               1 - (embedding <=> $1) AS similarity
        FROM document_chunks
        {where}
        ORDER BY embedding <=> $1
        LIMIT $2
        """,
        *args,
    )
    # the pgvector codec decodes `embedding` to a pgvector.Vector, not a plain
    # list — normalize it here so every caller downstream (MMR, cosine_similarity)
    # only ever deals with list[float], the same shape embed_query() returns.
    results = [dict(r) for r in rows]
    for r in results:
        r["embedding"] = r["embedding"].to_list()
    return results


async def keyword_search(
    conn: asyncpg.Connection, query_text: str, top_k: int = 5, document_id: int | None = None
) -> list[dict]:
    """Full-text search over the generated tsvector column, ranked by
    ts_rank. This is the keyword half of hybrid retrieval — it catches exact
    term matches (names, codes, numbers) that a semantic embedding can blur
    together with similar-but-wrong text."""
    where = "AND document_id = $3" if document_id is not None else ""
    args = [query_text, top_k] + ([document_id] if document_id is not None else [])
    rows = await conn.fetch(
        f"""
        SELECT id, document_id, chunk_index, chunk_text, metadata,
               ts_rank(tsv, plainto_tsquery('english', $1)) AS rank
        FROM document_chunks
        WHERE tsv @@ plainto_tsquery('english', $1)
        {where}
        ORDER BY rank DESC
        LIMIT $2
        """,
        *args,
    )
    return [dict(r) for r in rows]


async def list_documents(conn: asyncpg.Connection) -> list[dict]:
    rows = await conn.fetch(
        "SELECT id, filename, file_type, metadata, uploaded_at FROM documents ORDER BY uploaded_at DESC"
    )
    return [dict(r) for r in rows]


async def delete_document(conn: asyncpg.Connection, document_id: int) -> None:
    # document_chunks rows cascade-delete via the ON DELETE CASCADE foreign key
    await conn.execute("DELETE FROM documents WHERE id = $1", document_id)
