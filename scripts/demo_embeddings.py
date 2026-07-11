"""
Show what an embedding actually is and what cosine similarity measures.

Embeds a handful of sentences that fall into three topics (cats, markets,
food) and prints the pairwise cosine similarity matrix — same-topic pairs
should score noticeably higher than cross-topic pairs, which is the whole
mechanism retrieval later relies on: "close in vector space" == "close in
meaning".

Usage:
    python scripts/demo_embeddings.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from embeddings.embedder import embed_texts, cosine_similarity

SENTENCES = [
    "The cat sat on the mat.",              # 0 - cats
    "A feline rested on the rug.",          # 1 - cats (same meaning, different words)
    "The stock market crashed yesterday.",  # 2 - markets
    "Investors panicked as share prices fell sharply.",  # 3 - markets
    "I love eating pizza on Fridays.",      # 4 - food, unrelated to the others
]


def main():
    vectors = embed_texts(SENTENCES)
    print(f"Embedded {len(vectors)} sentences with '{config.EMBEDDING_MODEL}'")
    print(f"Vector dimension: {len(vectors[0])}\n")

    print("Pairwise cosine similarity (1.0 = identical meaning, 0.0 = unrelated):\n")
    print("      " + "".join(f"{i:>7}" for i in range(len(SENTENCES))))
    for i, vi in enumerate(vectors):
        row = "".join(f"{cosine_similarity(vi, vj):7.3f}" for vj in vectors)
        print(f"[{i}]  {row}   {SENTENCES[i]}")

    print(
        "\nExpect [0,1] (cats) and [2,3] (markets) to score higher than "
        "any pair involving [4] (food, unrelated topic)."
    )


if __name__ == "__main__":
    main()
