"""
Chunking strategies for RAG ingestion.

Chunking exists for two reasons: embedding models and LLM context windows
have finite input size, and retrieval precision degrades as chunks grow —
a large chunk full of one relevant sentence and 40 irrelevant ones dilutes
the embedding's meaning and buries the answer in the prompt. Every strategy
below trades off differently between:
  - fidelity: does a chunk boundary cut through a sentence/idea?
  - precision: smaller chunks retrieve more precisely but with less context
  - cost: more/smaller chunks means more embedding calls and DB rows

`chunk_document` is the entry point — it fans out per TextUnit (so page/
slide metadata survives onto every chunk) for prose documents, or groups
rows for table documents, which need a completely different approach (see
`structured_row_chunks`).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import tiktoken

from ingest.loaders import LoadedDocument, TableSheet


@dataclass
class Chunk:
    text: str
    metadata: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Strategy 1: fixed-size — the naive baseline
# ---------------------------------------------------------------------------

def fixed_size_chunks(text: str, chunk_size: int = 800, chunk_overlap: int = 120, **_) -> list[Chunk]:
    """Slice by raw character count, no regard for word/sentence boundaries.
    Fast and trivial to reason about, but a chunk can start or end mid-word,
    which can split a fact across two chunks and hurt both embedding quality
    and retrieval recall. Included as the baseline the other strategies
    improve on."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    chunks = []
    step = chunk_size - chunk_overlap
    for start in range(0, len(text), step):
        piece = text[start:start + chunk_size]
        if piece.strip():
            chunks.append(Chunk(text=piece, metadata={"strategy": "fixed", "char_start": start}))
        if start + chunk_size >= len(text):
            break
    return chunks


# ---------------------------------------------------------------------------
# Strategy 2: recursive character — the common "smart default"
# ---------------------------------------------------------------------------

_DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def recursive_character_chunks(
    text: str,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
    separators: list[str] | None = None,
    **_,
) -> list[Chunk]:
    """Recursively split on the highest-priority separator that fits
    (paragraph -> line -> sentence -> word -> character), then greedily pack
    the resulting pieces back together up to chunk_size, carrying
    chunk_overlap characters of trailing context into the next window. This
    is what most RAG tutorials mean by "the default splitter": it respects
    natural text boundaries instead of cutting mid-word like fixed-size."""
    separators = separators or _DEFAULT_SEPARATORS

    def split(fragment: str, seps: list[str]) -> list[str]:
        if not seps:
            return [fragment]
        sep, rest = seps[0], seps[1:]
        parts = fragment.split(sep) if sep else list(fragment)
        pieces = [p + sep for p in parts[:-1]] + ([parts[-1]] if parts else [])
        pieces = [p for p in pieces if p]
        out = []
        for p in pieces:
            out.extend([p] if len(p) <= chunk_size else split(p, rest))
        return out

    atoms = split(text, separators)

    chunks: list[Chunk] = []
    current = ""
    for atom in atoms:
        if current and len(current) + len(atom) > chunk_size:
            chunks.append(Chunk(text=current, metadata={"strategy": "recursive"}))
            current = current[-chunk_overlap:] if chunk_overlap else ""
        current += atom
    if current.strip():
        chunks.append(Chunk(text=current, metadata={"strategy": "recursive"}))
    return chunks


# ---------------------------------------------------------------------------
# Strategy 3: token-based — sized to what the model actually budgets in
# ---------------------------------------------------------------------------

def token_based_chunks(
    text: str,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
    encoding_name: str = "cl100k_base",
    **_,
) -> list[Chunk]:
    """Chunk by token count instead of character count. LLM context windows
    and embedding-model input limits are both measured in tokens, and one
    token is only ~4 English characters on average and varies by language —
    so this sizes chunks to what actually fills the model's budget instead
    of a character-count approximation of it."""
    enc = tiktoken.get_encoding(encoding_name)
    tokens = enc.encode(text)
    step = chunk_size - chunk_overlap
    chunks = []
    for start in range(0, len(tokens), step):
        window = tokens[start:start + chunk_size]
        piece = enc.decode(window)
        if piece.strip():
            chunks.append(Chunk(
                text=piece,
                metadata={"strategy": "token", "token_start": start, "token_count": len(window)},
            ))
        if start + chunk_size >= len(tokens):
            break
    return chunks


# ---------------------------------------------------------------------------
# Strategy 4: semantic — break where the topic actually shifts
# ---------------------------------------------------------------------------

def _split_sentences(text: str) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s for s in sentences if s.strip()]


def semantic_chunks(
    text: str,
    embed_fn: Callable[[list[str]], list[list[float]]],
    chunk_size: int = 800,
    chunk_overlap: int = 0,
    breakpoint_percentile: float = 95,
    **_,
) -> list[Chunk]:
    """Embed every sentence, then start a new chunk wherever consecutive
    sentences' cosine similarity drops into the most dissimilar
    `100 - breakpoint_percentile`% of the document — i.e. wherever the topic
    actually shifts, rather than at an arbitrary character count. This is
    the most expensive strategy (one embedding call per sentence at
    chunk-build time, not just per chunk) but produces topically coherent
    chunks. Takes embed_fn as a parameter rather than importing the embedder
    module directly, so chunking has no hard dependency on which embedding
    model/provider is in use."""
    sentences = _split_sentences(text)
    if len(sentences) <= 1:
        return [Chunk(text=text, metadata={"strategy": "semantic"})] if text.strip() else []

    embeddings = np.array(embed_fn(sentences))
    unit_vectors = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    similarities = np.sum(unit_vectors[:-1] * unit_vectors[1:], axis=1)
    distances = 1 - similarities

    threshold = np.percentile(distances, breakpoint_percentile)
    breakpoints = set(int(i) for i in np.where(distances > threshold)[0])  # break AFTER sentence i

    chunks: list[Chunk] = []
    current: list[str] = []
    for i, sentence in enumerate(sentences):
        current.append(sentence)
        if i in breakpoints or i == len(sentences) - 1:
            piece = " ".join(current)
            if len(piece) > chunk_size * 2:
                # topic segment ran long — fall back to recursive splitting within it
                chunks.extend(recursive_character_chunks(piece, chunk_size, chunk_overlap))
            else:
                chunks.append(Chunk(text=piece, metadata={"strategy": "semantic"}))
            current = []
    return chunks


# ---------------------------------------------------------------------------
# Strategy 5: parent-child — precise retrieval, generous generation context
# ---------------------------------------------------------------------------

def parent_child_chunks(
    text: str,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
    parent_multiplier: int = 4,
    **_,
) -> list[Chunk]:
    """Two-level split: large 'parent' windows give the LLM enough context to
    answer well; small 'child' windows give the retriever enough precision
    to find the right needle. Only the children are meant to be embedded —
    each child's metadata carries its full parent text, so a retriever can
    match on the precise child but the prompt-builder can expand to the
    parent for generation."""
    parent_size = chunk_size * parent_multiplier
    parents = recursive_character_chunks(text, chunk_size=parent_size, chunk_overlap=0)

    chunks: list[Chunk] = []
    for p_idx, parent in enumerate(parents):
        children = recursive_character_chunks(parent.text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for c_idx, child in enumerate(children):
            chunks.append(Chunk(
                text=child.text,
                metadata={
                    "strategy": "parent_child",
                    "parent_index": p_idx,
                    "child_index": c_idx,
                    "parent_text": parent.text,
                },
            ))
    return chunks


# ---------------------------------------------------------------------------
# Structured data: row-grouping instead of any of the above
# ---------------------------------------------------------------------------

def structured_row_chunks(table: TableSheet, rows_per_chunk: int = 20) -> list[Chunk]:
    """Group N rows per chunk instead of splitting by character count, which
    would slice through the middle of a row and sever the column/value
    relationship that gives the row meaning. Column headers are repeated in
    every chunk's text so each chunk reads correctly even out of context."""
    chunks = []
    for start in range(0, len(table.rows), rows_per_chunk):
        window = table.rows[start:start + rows_per_chunk]
        lines = [
            ", ".join(f"{col}: {row.get(col, '')}" for col in table.columns)
            for row in window
        ]
        text = f"Sheet: {table.name}\n" + "\n".join(lines)
        chunks.append(Chunk(
            text=text,
            metadata={
                "strategy": "structured_row",
                "sheet": table.name,
                "row_start": start,
                "row_end": start + len(window) - 1,
            },
        ))
    return chunks


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

STRATEGIES: dict[str, Callable[..., list[Chunk]]] = {
    "fixed": fixed_size_chunks,
    "recursive": recursive_character_chunks,
    "token": token_based_chunks,
    "semantic": semantic_chunks,
    "parent_child": parent_child_chunks,
}


def chunk_document(
    doc: LoadedDocument,
    strategy: str = "recursive",
    chunk_size: int = 800,
    chunk_overlap: int = 120,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
) -> list[Chunk]:
    """Apply a chunking strategy across every unit of a LoadedDocument,
    merging each unit's metadata (e.g. page/slide number) into every chunk
    it produces. Table documents always use row-grouping regardless of
    `strategy` — character/token/semantic splitting doesn't apply to rows."""
    if doc.kind == "table":
        chunks: list[Chunk] = []
        for table in doc.tables:
            chunks.extend(structured_row_chunks(table))
        return chunks

    fn = STRATEGIES.get(strategy)
    if fn is None:
        raise ValueError(f"Unknown chunk strategy: '{strategy}' (expected one of {list(STRATEGIES)})")
    if strategy == "semantic" and embed_fn is None:
        raise ValueError("strategy='semantic' requires embed_fn")

    chunks = []
    for unit in doc.text_units:
        if not unit.text.strip():
            continue
        pieces = fn(unit.text, chunk_size=chunk_size, chunk_overlap=chunk_overlap, embed_fn=embed_fn)
        for piece in pieces:
            chunks.append(Chunk(text=piece.text, metadata={**unit.metadata, **piece.metadata}))
    return chunks
