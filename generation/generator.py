"""
Wraps the local Ollama chat model. Two things live here:
  - a thin call/stream interface over langchain-ollama's ChatOllama, so the
    rest of the app (and later, the LangGraph generate node) works with
    plain message dicts and strings instead of langchain message types.
  - light output parsing: turning a free-text response into a Python list
    for intents that are naturally list-shaped (faq, action_items) — a
    caller wants structured items, not a paragraph to re-split itself.
"""
from __future__ import annotations

import re
from typing import Iterator

from langchain_ollama import ChatOllama

import config

_llm: ChatOllama | None = None


def _get_llm() -> ChatOllama:
    global _llm
    if _llm is None:
        _llm = ChatOllama(model=config.CHAT_MODEL, base_url=config.OLLAMA_BASE_URL, temperature=config.CHAT_TEMPERATURE)
    return _llm


def generate(messages: list[dict]) -> str:
    """One-shot call: send the assembled prompt messages, get the full
    response text back. Blocks until generation finishes."""
    response = _get_llm().invoke(messages)
    return response.content


def stream_generate(messages: list[dict]) -> Iterator[str]:
    """Yield response text incrementally as the model generates it, instead
    of blocking for the full answer — this is what an API endpoint should
    use so a user sees tokens appear instead of staring at a spinner."""
    for chunk in _get_llm().stream(messages):
        if chunk.content:
            yield chunk.content


_LIST_ITEM = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+(.*)")


def parse_list_response(text: str) -> list[str]:
    """Turn a bulleted/numbered free-text response into a plain list of
    strings — useful for faq/action_items intents where the caller wants
    structured items, not a paragraph to re-parse itself. Falls back to
    treating each non-empty line as one item if nothing looks like a
    bullet/number, so it degrades gracefully instead of returning nothing."""
    items = [m.group(1).strip() for line in text.splitlines() if (m := _LIST_ITEM.match(line))]
    if items:
        return items
    return [line.strip() for line in text.splitlines() if line.strip()]
