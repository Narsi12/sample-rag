"""
Run one real document through the full ingestion pipeline (load -> chunk ->
embed -> store) against your actual Postgres database, then query it back
with both similarity search and keyword search — the first time anything in
this project touches the real database instead of running purely in memory.

Requires: Postgres reachable at DATABASE_URL (.env) and Ollama serving
nomic-embed-text locally.

Usage:
    python scripts/demo_ingest.py
    python scripts/demo_ingest.py path/to/your/file.pdf
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import asyncpg

from db import vectorstore
from db.connection import DATABASE_URL, _init_connection
from db.models import CREATE_TABLES_SQL
from embeddings.embedder import embed_query
from ingest.pipeline import ingest_document

DEFAULT_FILE = Path(__file__).parent / "sample_docs" / "rag_explained.txt"


async def main():
    file_path = sys.argv[1] if len(sys.argv) > 1 else str(DEFAULT_FILE)
    filename = Path(file_path).name

    conn = await asyncpg.connect(DATABASE_URL)
    await _init_connection(conn)
    await conn.execute(CREATE_TABLES_SQL)

    # re-runnable: drop any previous ingestion of the same filename first
    for row in await conn.fetch("SELECT id FROM documents WHERE filename = $1", filename):
        await vectorstore.delete_document(conn, row["id"])

    document_id = await ingest_document(conn, file_path, filename)
    chunk_count = await conn.fetchval(
        "SELECT count(*) FROM document_chunks WHERE document_id = $1", document_id
    )
    print(f"Ingested '{filename}' -> document_id={document_id}, {chunk_count} chunks stored in Postgres")

    query = "How does chunking affect retrieval quality?"
    query_vector = embed_query(query)
    print(f"\n=== similarity_search: {query!r} ===")
    for r in await vectorstore.similarity_search(conn, query_vector, top_k=3):
        print(f"  similarity={r['similarity']:.3f}  {r['chunk_text'][:100]!r}")

    keyword = "cosine similarity"
    print(f"\n=== keyword_search: {keyword!r} ===")
    for r in await vectorstore.keyword_search(conn, keyword, top_k=3):
        print(f"  rank={r['rank']:.4f}  {r['chunk_text'][:100]!r}")

    await conn.close()


if __name__ == "__main__":
    asyncio.run(main())
