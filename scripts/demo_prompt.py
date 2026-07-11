"""
Retrieve real chunks from the database and assemble an actual prompt from
them, so you can read exactly what the LLM will see in Stage 7 before any
LLM is involved.

Usage:
    python scripts/demo_prompt.py
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import asyncpg

from db.connection import DATABASE_URL, _init_connection
from prompts.templates import build_prompt
from retrieval.retriever import similarity_retrieve


async def main():
    conn = await asyncpg.connect(DATABASE_URL)
    await _init_connection(conn)

    query = "What are the trade-offs between HNSW and IVFFlat?"
    chunks = await similarity_retrieve(conn, query, top_k=4)
    print(f"Retrieved {len(chunks)} chunks for: {query!r}\n")

    messages = build_prompt(query, chunks, intent="qa")
    print("=" * 70)
    print("SYSTEM MESSAGE:")
    print(messages[0]["content"])
    print("\n" + "=" * 70)
    print("USER MESSAGE:")
    print(messages[1]["content"])

    print("\n" + "=" * 70)
    print("Same chunks, intent='summarize' — only the system instruction changes:")
    print(build_prompt(query, chunks, intent="summarize")[0]["content"])

    print("\n" + "=" * 70)
    print("Same chunks, max_context_tokens=60 — watch chunks get dropped from the tail:")
    tiny = build_prompt(query, chunks, intent="qa", max_context_tokens=60)
    print(tiny[1]["content"])

    await conn.close()


if __name__ == "__main__":
    asyncio.run(main())
