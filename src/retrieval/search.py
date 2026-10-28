"""Recuperador con filtro temporal: la única puerta de entrada al índice para agentes y baselines."""
from __future__ import annotations

import re

from .embedder import Embedder
from .index import Hit, VectorIndex


class Retriever:
    def __init__(self, index: VectorIndex, embedder: Embedder):
        self.index = index
        self.embedder = embedder

    def search(self, query: str, max_chapter: int, k: int = 8, doc_types: list[str] | None = None) -> list[Hit]:
        """Top-k de chunks con ``chapter <= max_chapter`` (consulta en español o inglés)."""
        vec = self.embedder.encode([query])[0]
        return self.index.search(vec, query, k, max_chapter=max_chapter, doc_types=doc_types)


def format_hit(h: Hit) -> str:
    """Una línea de cita para los prompts: ``[Cap. 12 | Long Summary] texto``."""
    m = h.metadata
    if m.get("doc_type") == "chapter":
        tag = f"Cap. {m.get('chapter')} | {m.get('section', '')}"
    else:
        tag = f"{m.get('title', '')} | {m.get('section', '')}"
    body = h.text.split("\n", 1)[-1] if h.text.startswith("[Chapter") else re.sub(r"^\[Doc:[^\]]*\]\s*", "", h.text)
    return f"[{tag}] {body.strip()}"


def format_hits(hits: list[Hit], max_chars: int = 6000) -> str:
    out, used = [], 0
    for h in hits:
        line = format_hit(h)
        if used + len(line) > max_chars:
            break
        out.append(line)
        used += len(line)
    return "\n\n".join(out)
