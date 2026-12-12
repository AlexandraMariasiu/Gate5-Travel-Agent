"""RAG-grounded travel-guide Q&A with explicit source citations."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Sequence
from typing import Any

from src.config import RAG_TOP_K
from src.models.slm_client import ask_model
from src.rag.retrieval import retrieve_travel_notes

from .models import AgentResponse, Intent, ResponseStatus

RetrieveNotesFn = Callable[..., dict[str, Any]]
AskModelFn = Callable[..., str]

INSUFFICIENT_CONTEXT_MARKER = "INSUFFICIENT_LOCAL_CONTEXT"
GUIDE_SYSTEM_PROMPT = (
    "You are Gate5, a helpful travel assistant answering questions strictly from verified local travel notes.\n\n"
    "Rules:\n"
    "- Answer using ONLY the retrieved passages in the user message.\n"
    "- Cite the source title or URL for your main points.\n"
    "- Do NOT invent ticket prices, live schedules, current strikes, or facts not present in the passages.\n"
    "- If the passages are about a different city or do not actually answer the user's question, "
    f"reply with exactly: {INSUFFICIENT_CONTEXT_MARKER}\n"
    "- Keep the answer clear, practical, and concise.\n"
)
INSUFFICIENT_CONTEXT_MESSAGE = (
    "I don't have verified local travel notes that cover this question, so I won't guess or invent "
    "tips, prices, or schedules. I currently have local guides for general Rome travel advice "
    "(transport, neighborhoods, food customs, etiquette, rainy days, and safety)."
)


def format_rag_context(results: Sequence[dict[str, Any]]) -> str:
    """Format retrieved chunks into a structured context block for the SLM."""
    blocks: list[str] = []
    for idx, item in enumerate(results, start=1):
        source_type = item.get("source_type") or "unknown"
        section = item.get("section") or item.get("title") or "general"
        source_url = item.get("source_url") or item.get("file_path") or "local"
        text = (item.get("text") or "").strip()
        blocks.append(
            f"Passage {idx}:\n"
            f"[Source Type]: {source_type}\n"
            f"[Section]: {section}\n"
            f"[Source URL]: {source_url}\n"
            f"[Passage Text]: {text}"
        )
    return "\n\n".join(blocks)


def build_guide_prompt(question: str, results: Sequence[dict[str, Any]]) -> str:
    """Build the user message containing retrieved travel notes and the user's question."""
    context = format_rag_context(results)
    return f"Retrieved passages:\n{context}\n\nUser question:\n{question}"


def _accepts_system_prompt(ask_fn: AskModelFn) -> bool:
    try:
        params = inspect.signature(ask_fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        p.name == "system_prompt" or p.kind == inspect.Parameter.VAR_KEYWORD
        for p in params
    )


def _extract_sources(results: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build deduplicated source references ready for AgentResponse and the UI."""
    sources: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for item in results:
        title = item.get("title") or item.get("section") or "Travel note"
        url = item.get("source_url") or ""
        key = (title, url)
        if key in seen:
            continue
        seen.add(key)
        sources.append(
            {
                "title": title,
                "section": item.get("section", ""),
                "source_type": item.get("source_type", ""),
                "source_url": url,
                "chunk_id": item.get("chunk_id", ""),
            }
        )
    return sources


def answer_guide_question(
    user_message: str,
    *,
    retrieve_fn: RetrieveNotesFn = retrieve_travel_notes,
    ask_fn: AskModelFn = ask_model,
    city: str | None = None,
    topic: str | None = None,
    top_k: int = RAG_TOP_K,
) -> AgentResponse:
    """Answer a travel-guide question using retrieved local notes and explicit citations."""
    try:
        payload = retrieve_fn(user_message, city=city, topic=topic, top_k=top_k)
    except Exception as exc:
        return AgentResponse(
            intent=Intent.GUIDE_QUESTION,
            status=ResponseStatus.ERROR,
            message=f"I couldn't search the local travel notes ({exc}).",
        )

    status = payload.get("status") if isinstance(payload, dict) else None
    results = (payload.get("results") or []) if isinstance(payload, dict) else []
    if status != "ok" or not results:
        return AgentResponse(
            intent=Intent.GUIDE_QUESTION,
            status=ResponseStatus.NOT_FOUND,
            message=INSUFFICIENT_CONTEXT_MESSAGE,
        )

    user_prompt = build_guide_prompt(user_message, results)
    try:
        raw = (
            ask_fn(user_prompt, system_prompt=GUIDE_SYSTEM_PROMPT)
            if _accepts_system_prompt(ask_fn)
            else ask_fn(f"{GUIDE_SYSTEM_PROMPT}\n\n{user_prompt}")
        )
        answer = (raw or "").strip()
    except Exception as exc:
        return AgentResponse(
            intent=Intent.GUIDE_QUESTION,
            status=ResponseStatus.ERROR,
            message=f"I couldn't generate an answer from the travel notes ({exc}).",
        )

    if not answer:
        return AgentResponse(
            intent=Intent.GUIDE_QUESTION,
            status=ResponseStatus.ERROR,
            message="I received an empty response while answering your travel question.",
        )

    if INSUFFICIENT_CONTEXT_MARKER in answer:
        return AgentResponse(
            intent=Intent.GUIDE_QUESTION,
            status=ResponseStatus.NOT_FOUND,
            message=INSUFFICIENT_CONTEXT_MESSAGE,
        )

    return AgentResponse(
        intent=Intent.GUIDE_QUESTION,
        status=ResponseStatus.OK,
        message=answer,
        sources=_extract_sources(results),
    )
