"""Parseo de infoboxes (``Char Box``, ``Chapter Box``, ``Arc Box``) con mwparserfromhell.

Se localiza la plantilla en el wikitext, se recorta por emparejamiento de llaves y
solo ese trozo pasa por ``mwparserfromhell`` (parsear páginas enteras de 70 KB es lento).
"""
from __future__ import annotations

import re

import mwparserfromhell

from .cleaner import clean_inline, extract_links

CHAR_BOX = "char box"
CHAPTER_BOX = "chapter box"
ARC_BOX = "arc box"

_FLASHBACK_NOTES = re.compile(
    r"flashback|cover|poster|picture|photo|portrait|memory|mention|statue|voice|"
    r"hallucination|illusion|dream|silhouette|shadow|painting|drawing|corpse|body|remains|skeleton"
)
_STATUS_MAP = {"": "alive", "0": "alive", "alive": "alive", "1": "unknown", "unknown": "unknown",
               "2": "deceased", "deceased": "deceased", "dead": "deceased"}


def extract_template_text(wikitext: str, template_name: str) -> str | None:
    """Devuelve el texto completo (``{{Nombre ... }}``) de la primera plantilla con ese nombre."""
    m = re.search(r"\{\{\s*" + re.escape(template_name).replace(r"\ ", r"[ _]") + r"\s*[|\n}]", wikitext, re.IGNORECASE)
    if not m:
        return None
    start = m.start()
    depth, i, n = 0, start, len(wikitext)
    while i < n - 1:
        two = wikitext[i : i + 2]
        if two == "{{":
            depth += 1
            i += 2
        elif two == "}}":
            depth -= 1
            i += 2
            if depth == 0:
                return wikitext[start:i]
        else:
            i += 1
    return None


def parse_template_params(template_text: str) -> dict[str, str]:
    """Parámetros crudos (sin limpiar) de una plantilla, con claves en minúsculas."""
    code = mwparserfromhell.parse(template_text)
    templates = code.filter_templates(recursive=False)
    if not templates:
        return {}
    params: dict[str, str] = {}
    for p in templates[0].params:
        key = str(p.name).strip().lower()
        params.setdefault(key, str(p.value).strip())
    return params


# --------------------------------------------------------------------------- #
# Char Box
# --------------------------------------------------------------------------- #

def _first_chapter(raw_first: str) -> int | None:
    nums = [int(n) for n in re.findall(r"\[\[\s*Chapter[ _](\d+)\s*(?:\||\]\])", raw_first)]
    if not nums:
        nums = [int(n) for n in re.findall(r"Chapter[ _](\d+)", raw_first)]
    return min(nums) if nums else None


def _parse_affiliations(raw: str) -> list[dict]:
    """``[[A]]; [[B]] (former)`` -> ``[{name, former}]``."""
    raw = re.sub(r"\{\{\s*Qref[^{}]*\}\}", "", raw, flags=re.IGNORECASE)
    raw = re.sub(r"<ref[^>]*>.*?</ref>", "", raw, flags=re.DOTALL | re.IGNORECASE)
    segments = re.split(r";|<br\s*/?>|\n", raw)
    out: list[dict] = []
    seen: set[str] = set()
    for seg in segments:
        links = extract_links(seg)
        if not links:
            continue
        former = bool(re.search(r"former|ex-|disbanded|defunct|\(deceased\)|formerly", seg, re.IGNORECASE))
        for name in links:
            if name not in seen:
                seen.add(name)
                out.append({"name": name, "former": former})
    return out


def parse_char_box(wikitext: str) -> dict | None:
    """Infobox de personaje normalizado, o ``None`` si la página no tiene ``Char Box``."""
    tpl = extract_template_text(wikitext, CHAR_BOX)
    if tpl is None:
        return None
    raw = parse_template_params(tpl)
    status_raw = clean_inline(raw.get("status", "")).lower()
    aliases: list[str] = []
    for key in ("alias", "ename"):
        if raw.get(key):
            for a in clean_inline(raw[key]).split(";"):
                a = re.sub(r"\s*\([^)]*\)\s*$", "", a).strip()  # "Name (VIZ, Funimation)" -> "Name"
                if a:
                    aliases.append(a)
    cleaned = {k: clean_inline(v) for k, v in raw.items() if k not in {"colorscheme", "switch"}}
    return {
        "status": _STATUS_MAP.get(status_raw, "alive"),
        "debut_chapter": _first_chapter(raw.get("first", "")),
        "affiliations": _parse_affiliations(raw.get("affiliation", "")),
        "occupations": [o.strip() for o in clean_inline(raw.get("occupation", "")).split(";") if o.strip()],
        "origin": cleaned.get("origin", ""),
        "aliases": aliases,
        "epithet": cleaned.get("epithet", ""),
        "bounty": cleaned.get("bounty", ""),
        "jname": cleaned.get("jname", ""),
        "raw": cleaned,
    }


# --------------------------------------------------------------------------- #
# Capítulos y arcos
# --------------------------------------------------------------------------- #

_CHAPTER_TITLE_RE = re.compile(r"^Chapter (\d+)$")
_ARC_NAVBOX_RE = re.compile(r"\{\{\s*([^{}|\n]+? Arc)\s*\}\}")


def chapter_number(title: str) -> int | None:
    m = _CHAPTER_TITLE_RE.match(title)
    return int(m.group(1)) if m else None


def parse_chapter_box(wikitext: str) -> dict | None:
    tpl = extract_template_text(wikitext, CHAPTER_BOX)
    if tpl is None:
        return None
    raw = parse_template_params(tpl)
    return {
        "title": clean_inline(raw.get("title", "")),
        "ename": clean_inline(raw.get("ename", "")),
        "jname": clean_inline(raw.get("jname", "")),
        "page": clean_inline(raw.get("page", "")),
    }


def chapter_arc(wikitext: str) -> str | None:
    """Arco al que pertenece un capítulo (navbox ``{{Xxx Arc}}`` del final de la página)."""
    tail = wikitext[-1500:]
    matches = _ARC_NAVBOX_RE.findall(tail)
    return matches[0].strip() if matches else None


def parse_arc_box(wikitext: str) -> dict | None:
    tpl = extract_template_text(wikitext, ARC_BOX)
    if tpl is None:
        return None
    raw = parse_template_params(tpl)

    def link(key: str) -> str:
        links = extract_links(raw.get(key, ""))
        return links[0] if links else ""

    return {"prev": link("prev"), "next": link("next")}


def is_present_note(note: str) -> bool:
    """¿La anotación de la CharTable indica aparición 'real' (en presente) del personaje?"""
    return not _FLASHBACK_NOTES.search(note or "")
