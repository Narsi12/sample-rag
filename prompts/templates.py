"""
Turns retrieved chunks + the user's message into the actual message list
sent to the LLM. Two concerns live here:

  - grounding: instructing the model to answer only from the provided
    context, so answers are traceable back to real document text instead of
    the model inventing something plausible-sounding from its training data
    (hallucination).
  - context budgeting: the packed context + question + instructions all
    have to fit inside the model's window. Chunks arrive already ranked by
    the retriever, so they're packed in that order and the tail is dropped
    once the budget runs out — a half-sentence of extra context is worse
    than one fewer excerpt.
"""
from __future__ import annotations

import tiktoken

import config

INTENTS = {
    "qa": (
        "Answer the user's question using only the CONTEXT below. If the context does not contain "
        "enough information to answer, say so explicitly instead of guessing."
    ),
    "summarize": (
        "Write a concise summary of the CONTEXT below, covering its main points in a few sentences or "
        "a short bulleted list. Do not add information that isn't in the context."
    ),
    "simplify": (
        "Explain the CONTEXT below in simple, plain language, as if to someone with no background in "
        "the topic. Avoid jargon; define any technical term you have to use."
    ),
    "faq": (
        "Generate a list of frequently asked questions and answers that the CONTEXT below would help "
        "answer. Base every question and answer only on information actually present in the context."
    ),
    "action_items": (
        "Extract a list of concrete action items, tasks, or next steps mentioned in the CONTEXT below. "
        "If none are present, say so explicitly rather than inventing any."
    ),
}

GROUNDING_INSTRUCTIONS = (
    "You are answering strictly from the CONTEXT excerpts below, taken from a document the user "
    "uploaded. Do not use outside knowledge, and do not fill gaps with assumptions. Each excerpt is "
    'numbered — refer to excerpt numbers (e.g. "[2]") when it helps show where an answer came from.'
)

# Ollama models don't expose a Python tokenizer, so cl100k_base (same
# encoding used for the "token" chunking strategy in Stage 2) is used as a
# budget *estimate* here, not an exact count for llama3.2.
_ENCODING = tiktoken.get_encoding("cl100k_base")


def _count_tokens(text: str) -> int:
    return len(_ENCODING.encode(text))


def _label_for(metadata: dict) -> str:
    bits = [f"{key} {metadata[key]}" for key in ("page", "slide", "sheet") if key in metadata]
    return f" ({', '.join(bits)})" if bits else ""


def format_context(chunks: list[dict], max_tokens: int = config.MAX_CONTEXT_TOKENS) -> str:
    """Number each chunk and pack them, in the order given, until the token
    budget runs out. Chunks are dropped whole from the tail rather than
    truncated mid-text."""
    parts: list[str] = []
    used = 0
    for i, chunk in enumerate(chunks, start=1):
        piece = f"[{i}]{_label_for(chunk.get('metadata', {}))}: {chunk['chunk_text']}"
        piece_tokens = _count_tokens(piece)
        if used + piece_tokens > max_tokens:
            break
        parts.append(piece)
        used += piece_tokens
    return "\n\n".join(parts)


def build_prompt(
    query: str,
    chunks: list[dict],
    intent: str = "qa",
    max_context_tokens: int = config.MAX_CONTEXT_TOKENS,
) -> list[dict]:
    """Assemble the chat message list for the LLM: a system message with the
    grounding + intent instructions, and a user message with the packed
    context and the user's actual request."""
    if intent not in INTENTS:
        raise ValueError(f"Unknown intent: '{intent}' (expected one of {list(INTENTS)})")

    context = format_context(chunks, max_context_tokens)
    system = f"{GROUNDING_INSTRUCTIONS}\n\nTask: {INTENTS[intent]}"
    user = f"CONTEXT:\n{context}\n\nUSER REQUEST:\n{query}"

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
