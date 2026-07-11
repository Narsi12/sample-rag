"""
First real end-to-end run: retrieve -> build prompt -> call the local LLM
-> get a grounded answer back. Also exercises streaming, list-output
parsing, and — importantly — tests whether the grounding instructions
actually stop the model from hallucinating when the answer isn't in the
retrieved context.

Requires Ollama serving llama3.2:3b locally.

Usage:
    python scripts/demo_generate.py
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import asyncpg

from db.connection import DATABASE_URL, _init_connection
from generation.generator import generate, parse_list_response, stream_generate
from prompts.templates import build_prompt
from retrieval.retriever import similarity_retrieve


async def main():
    conn = await asyncpg.connect(DATABASE_URL)
    await _init_connection(conn)

    # 1. A real grounded question
    query = "What are the trade-offs between HNSW and IVFFlat?"
    chunks = await similarity_retrieve(conn, query, top_k=4)
    messages = build_prompt(query, chunks, intent="qa")
    print("=" * 70)
    print(f"QA: {query!r}\n")
    print(generate(messages))

    # 2. Streaming — print tokens as they arrive instead of waiting
    print("\n" + "=" * 70)
    print("Streaming a summary request:\n")
    summary_messages = build_prompt("Summarize this document", chunks, intent="summarize")
    for token in stream_generate(summary_messages):
        print(token, end="", flush=True)
    print()

    # 3. List-shaped intent -> parsed into a real Python list
    print("\n" + "=" * 70)
    action_messages = build_prompt("Extract action items", chunks, intent="action_items")
    raw = generate(action_messages)
    print("Raw response:\n", raw)
    print("\nParsed list:", parse_list_response(raw))

    # 4. Grounding test: retrieve from THIS corpus but ask something it can't answer
    print("\n" + "=" * 70)
    off_topic_query = "What is the capital of France?"
    off_topic_chunks = await similarity_retrieve(conn, off_topic_query, top_k=4)
    off_topic_messages = build_prompt(off_topic_query, off_topic_chunks, intent="qa")
    print(f"Grounding test — asking something NOT in the corpus: {off_topic_query!r}\n")
    print(generate(off_topic_messages))

    await conn.close()


if __name__ == "__main__":
    asyncio.run(main())
