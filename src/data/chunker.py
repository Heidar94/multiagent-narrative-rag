"""Chunking del corpus canon para el índice vectorial.

* Capítulos: un chunk para el *Short Summary*, varios para el *Long Summary*, otro
  para las *Chapter Notes* (hechos canónicos puntuales) y otro con los personajes
  presentes. Metadato ``chapter`` = nº de capítulo -> filtro temporal ``chapter <= N``.
* Fichas de personaje: SOLO secciones estables (Apariencia, Personalidad) y subpáginas
  ``/Personality``. El resto de la ficha está escrito "desde el presente" y contiene
  spoilers posteriores a N. El metadato ``chapter`` es el capítulo de debut, de modo que
  un personaje que aún no ha aparecido en N no se recupera.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Iterable, Iterator

from .cleaner import split_sections


@dataclass
class Chunk:
    id: str
    text: str                      # texto que se embebe (lleva el prefijo [Doc: ...])
    metadata: dict = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @staticmethod
    def from_json(line: str) -> "Chunk":
        d = json.loads(line)
        return Chunk(d["id"], d["text"], d["metadata"])


def _words(s: str) -> int:
    return len(s.split())


def pack_paragraphs(paragraphs: list[str], max_words: int) -> list[str]:
    """Agrupa párrafos consecutivos hasta ``max_words``; parte los párrafos gigantes por frases."""
    pieces: list[str] = []
    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        if _words(para) <= max_words:
            pieces.append(para)
            continue
        sentences = re.split(r"(?<=[.!?])\s+", para)
        buf: list[str] = []
        for s in sentences:
            if buf and _words(" ".join(buf + [s])) > max_words:
                pieces.append(" ".join(buf))
                buf = []
            buf.append(s)
        if buf:
            pieces.append(" ".join(buf))
    groups: list[str] = []
    cur: list[str] = []
    for piece in pieces:
        if cur and _words("\n\n".join(cur + [piece])) > max_words:
            groups.append("\n\n".join(cur))
            cur = []
        cur.append(piece)
    if cur:
        groups.append("\n\n".join(cur))
    return groups


def _find(sections: list[dict], *names: str) -> dict | None:
    wanted = {n.lower() for n in names}
    for s in sections:
        if s["heading"].lower() in wanted:
            return s
    return None


def chunk_chapter(rec: dict, max_words: int = 220) -> list[Chunk]:
    n = rec["chapter"]
    title = rec.get("chapter_title") or ""
    arc = rec.get("arc") or ""
    sections = split_sections(rec["text"])
    base_meta = {"doc_type": "chapter", "chapter": n, "title": rec["title"], "arc": arc}
    head = f"[Chapter {n}" + (f" — {title}" if title else "") + (f" | {arc}" if arc else "") + "]"
    chunks: list[Chunk] = []

    def add(section: str, body: str, idx: int) -> None:
        chunks.append(Chunk(
            id=f"ch{n:04d}-{re.sub(r'[^a-z]+', '', section.lower())[:12]}-{idx}",
            text=f"{head} {section}\n{body}",
            metadata={**base_meta, "section": section},
        ))

    short = _find(sections, "Short Summary")
    if short and short["body"]:
        add("Short Summary", short["body"], 0)
    long_ = _find(sections, "Long Summary")
    if long_ and long_["body"]:
        for i, g in enumerate(pack_paragraphs(long_["body"].split("\n\n"), max_words)):
            add("Long Summary", g, i)
    notes = _find(sections, "Chapter Notes")
    if notes and notes["body"]:
        bullets = [b for b in notes["body"].split("\n") if b.strip()]
        for i, g in enumerate(pack_paragraphs(["\n".join(bullets)], max_words * 2) if bullets else []):
            add("Chapter Notes", g, i)
    if rec.get("characters"):
        names = [c["name"] + (f" ({c['note']})" if c["note"] else "") for c in rec["characters"]]
        add("Characters", "Characters appearing: " + "; ".join(names), 0)
    return chunks


def chunk_entity(
    rec: dict,
    allowed_sections: Iterable[str],
    max_words: int = 220,
    debut_chapter: int | None = None,
) -> list[Chunk]:
    """Chunks de las secciones estables de una ficha de personaje."""
    allowed = {s.lower() for s in allowed_sections}
    box = rec.get("infobox") or {}
    chapter = debut_chapter if debut_chapter is not None else (box.get("debut_chapter") or 0)
    sections = split_sections(rec["text"])
    chunks: list[Chunk] = []
    for sec in sections:
        top = sec["path"].split(" > ")[0].lower()
        if top not in allowed or not sec["body"]:
            continue
        label = sec["path"] or "Intro"
        meta = {"doc_type": "entity", "chapter": chapter, "title": rec["title"], "section": label,
                "arc": "", "kind": rec["kind"]}
        for i, g in enumerate(pack_paragraphs(sec["body"].split("\n\n"), max_words)):
            chunks.append(Chunk(
                id=f"ent-{rec['id']}-{re.sub(r'[^a-z]+', '', label.lower())[:12]}-{i}",
                text=f"[Doc: {rec['title']} | {label}] {g}",
                metadata=meta,
            ))
    return chunks


def chunk_subpage(rec: dict, parent_debut: int, max_words: int = 220) -> list[Chunk]:
    """Subpágina estable (p. ej. ``X/Personality``)."""
    section = rec["title"].split("/", 1)[1]
    parent = rec["parent"] or rec["title"]
    meta = {"doc_type": "entity", "chapter": parent_debut, "title": parent, "section": section,
            "arc": "", "kind": "subpage"}
    chunks = []
    for i, g in enumerate(pack_paragraphs(rec["text"].split("\n\n"), max_words)):
        chunks.append(Chunk(
            id=f"sub-{rec['id']}-{i}",
            text=f"[Doc: {parent} | {section}] {g}",
            metadata=meta,
        ))
    return chunks


def _unique_ids(chunks: Iterable[Chunk]) -> Iterator[Chunk]:
    """Garantiza ids únicos (los slugs de sección truncados pueden colisionar)."""
    seen: dict[str, int] = {}
    for c in chunks:
        n = seen.get(c.id, 0)
        seen[c.id] = n + 1
        if n:
            c.id = f"{c.id}~{n}"
        yield c


def build_chunks(
    articles: Iterable[dict],
    entity_sections: Iterable[str] = ("appearance", "personality"),
    entity_subpages: Iterable[str] = ("personality",),
    max_words: int = 220,
) -> Iterator[Chunk]:
    """Genera todos los chunks canon. Requiere el JSONL completo (necesita el debut del padre)."""
    yield from _unique_ids(_build_chunks(articles, entity_sections, entity_subpages, max_words))


def _build_chunks(articles, entity_sections, entity_subpages, max_words) -> Iterator[Chunk]:
    articles = list(articles)
    debut: dict[str, int] = {}
    for r in articles:
        if r["kind"] == "character" and r["canon"]:
            debut[r["title"]] = (r.get("infobox") or {}).get("debut_chapter") or 0
    sub_ok = {s.lower() for s in entity_subpages}

    for r in articles:
        if not r["canon"]:
            continue
        if r["kind"] == "chapter" and r["chapter"]:
            yield from chunk_chapter(r, max_words)
        elif r["kind"] == "character":
            yield from chunk_entity(r, entity_sections, max_words)
        elif r["kind"] == "subpage" and r["parent"] in debut:
            if r["title"].split("/", 1)[1].lower() in sub_ok:
                yield from chunk_subpage(r, debut[r["parent"]], max_words)
