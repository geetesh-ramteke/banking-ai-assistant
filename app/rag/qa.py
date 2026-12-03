"""Grounded answer generation with page-level citations."""
from __future__ import annotations

import re

from app.llm import LLM
from app.rag.retriever import Hit

SYSTEM = """You are a bank's customer-support assistant. Answer ONLY from the numbered context passages.
Rules:
- Cite every factual sentence with passage numbers like [1] or [2][3].
- If the passages do not contain the answer, reply exactly: NOT_ENOUGH_INFO
- Never invent fees, limits, dates, or phone numbers. Be concise (max 4 sentences)."""


def answer(question: str, hits: list[Hit], llm: LLM) -> tuple[str | None, list[dict]]:
    """Returns (text or None if the model could not ground an answer, citations)."""
    if llm.available:
        ctx = "\n\n".join(f"[{i + 1}] ({h.doc}, p.{h.page}) {h.text}" for i, h in enumerate(hits))
        text = llm.complete(SYSTEM, f"Context:\n{ctx}\n\nQuestion: {question}")
        if "NOT_ENOUGH_INFO" in text:
            return None, []
        used = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text) if 0 < int(n) <= len(hits)})
        if not used:  # uncited answers are not allowed to ship
            return None, []
    else:  # extractive fallback keeps the demo useful without an API key
        top = hits[0]
        sentences = re.split(r"(?<=[.!?])\s+", top.text)
        text = " ".join(sentences[:2]) + " [1]"
        used = [1]
    cites = [{"ref": n, "doc": hits[n - 1].doc, "page": hits[n - 1].page} for n in used]
    return text, cites
