"""
Wraps the embedding model so the rest of the pipeline calls embed_texts()
without caring which provider is behind it — swap config.EMBEDDING_MODEL
(or the OllamaEmbeddings call below for a different provider entirely) and
nothing else in the codebase changes.

Also holds cosine_similarity(): the actual math behind "semantic search",
spelled out here rather than imported from a library, because seeing that
it's a three-line function is most of the point of this stage.
"""
from __future__ import annotations

import numpy as np
from langchain_ollama import OllamaEmbeddings

import config

_embedder: OllamaEmbeddings | None = None


def _get_embedder() -> OllamaEmbeddings:
    global _embedder
    if _embedder is None:
        _embedder = OllamaEmbeddings(model=config.EMBEDDING_MODEL, base_url=config.OLLAMA_BASE_URL)
    return _embedder


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a batch of chunks for storage. Batching (one call for N texts)
    rather than one call per text is why this takes a list, not a string."""
    if not texts:
        return []
    return _get_embedder().embed_documents(texts)


def embed_query(text: str) -> list[float]:
    """Embed a single query string, kept as its own function (not just
    embed_texts([text])[0]) because some embedding models encode queries and
    documents asymmetrically. Keeping the call sites distinct means swapping
    to such a model later doesn't require hunting down every place a query
    was accidentally embedded with the document encoder."""
    return _get_embedder().embed_query(text)


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """cos(theta) between two vectors: how aligned their directions are,
    independent of magnitude. 1.0 = same direction (same meaning), 0.0 =
    unrelated, -1.0 = opposite. This is the distance metric behind nearly
    every vector database's "similarity search", pgvector's `<=>` operator
    included."""
    va, vb = np.array(a), np.array(b)
    return float(np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb)))
