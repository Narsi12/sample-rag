"""
Orchestrates the full ingestion pipeline: load -> chunk -> embed -> store.
Plain async Python, no LangGraph here — Stage 8 wraps this same sequence as
LangGraph node(s) rather than duplicating the logic, so this function is
also what those nodes end up calling.
"""
from __future__ import annotations

import asyncpg

import config
from db import vectorstore
from embeddings.embedder import embed_texts
from ingest.chunking import chunk_document
from ingest.loaders import load_document


async def ingest_document(
    conn: asyncpg.Connection,
    path: str,
    filename: str,
    strategy: str = config.CHUNK_STRATEGY,
    chunk_size: int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP,
) -> int:
    """Run one file through load -> chunk -> embed -> store and return its new document_id."""
    doc = load_document(path, filename=filename)

    embed_fn = embed_texts if strategy == "semantic" else None
    chunks = chunk_document(
        doc, strategy=strategy, chunk_size=chunk_size, chunk_overlap=chunk_overlap, embed_fn=embed_fn
    )
    if not chunks:
        raise ValueError(f"'{filename}' produced no chunks — empty or unparseable file")

    embeddings = embed_texts([c.text for c in chunks])

    document_id = await vectorstore.insert_document(
        conn, filename=filename, file_type=doc.file_type, storage_path=path, metadata=doc.metadata
    )
    await vectorstore.insert_chunks(conn, document_id, chunks, embeddings)
    return document_id
