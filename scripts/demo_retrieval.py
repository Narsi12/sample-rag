"""
Compare similarity / MMR / hybrid retrieval on the same query against a real
Postgres-backed corpus, so the differences between modes are visible on
actual output instead of just theory.

Ingests both sample docs with a smaller chunk size than the Stage 4 demo
(so there's a bigger, more redundant candidate pool for MMR/hybrid to work
with), then runs three queries chosen to highlight each mode:

  1. A concept the corpus discusses from several angles (good for MMR: does
     it avoid returning 3 near-duplicate restatements of the same idea?)
  2. A rare, specific identifier (good for hybrid: does keyword search
     rescue an exact match that semantic search alone might rank low?)

Usage:
    python scripts/demo_retrieval.py
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import asyncpg

from db import vectorstore
from db.connection import DATABASE_URL, _init_connection
from db.models import CREATE_TABLES_SQL
from ingest.pipeline import ingest_document
from retrieval.retriever import hybrid_retrieve, mmr_retrieve, similarity_retrieve

SAMPLE_DIR = Path(__file__).parent / "sample_docs"
FILES = ["rag_explained.txt", "vector_db_notes.txt"]


def show(label: str, results: list[dict], score_key: str):
    print(f"\n--- {label} ---")
    for r in results:
        print(f"  {score_key}={r[score_key]:.3f}  {r['chunk_text'][:90]!r}")


async def main():
    conn = await asyncpg.connect(DATABASE_URL)
    await _init_connection(conn)
    await conn.execute(CREATE_TABLES_SQL)

    for filename in FILES:
        for row in await conn.fetch("SELECT id FROM documents WHERE filename = $1", filename):
            await vectorstore.delete_document(conn, row["id"])
        await ingest_document(conn, str(SAMPLE_DIR / filename), filename, chunk_size=250, chunk_overlap=40)

    total = await conn.fetchval("SELECT count(*) FROM document_chunks")
    print(f"Ingested {len(FILES)} documents, {total} chunks total in the pool\n")
    print("=" * 70)

    query = "How do approximate nearest neighbor algorithms work?"
    print(f"Query: {query!r}  (top_k=3)")
    show("similarity", await similarity_retrieve(conn, query, top_k=3), "similarity")
    show("mmr", await mmr_retrieve(conn, query, top_k=3), "similarity")

    print("\n" + "=" * 70)
    keyword_query = "XK-7734"
    print(f"Query: {keyword_query!r}  (a rare exact identifier, top_k=3)")
    show("similarity (semantic only)", await similarity_retrieve(conn, keyword_query, top_k=3), "similarity")
    show("hybrid (semantic + keyword via RRF)", await hybrid_retrieve(conn, keyword_query, top_k=3), "rrf_score")

    await conn.close()


if __name__ == "__main__":
    asyncio.run(main())
