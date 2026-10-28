"""Limpieza de wikitext de One Piece Wiki -> Markdown legible para RAG.

Cambios respecto a la v1:
  * Las plantillas ``{{...}}`` ya no se borran a ciegas: las que llevan texto
    útil (``Nihongo``, ``W``, ``Ruby``, ``B``...) se sustituyen por su contenido
    y el resto (``Qref``, ``Sort``, navboxes...) se eliminan sin dejar huecos.
  * La tabla ``CharTable`` de cada capítulo se interpreta y se vuelve a
    escribir como una línea "Characters: ..." (antes la sección salía vacía).
  * Utilidades para sacar categorías, enlaces y secciones.
"""
from __future__ import annotations

import re

# --------------------------------------------------------------------------- #
# Extracción de metadatos "crudos"
# --------------------------------------------------------------------------- #

_CATEGORY_RE = re.compile(r"\[\[\s*Category\s*:\s*([^\]|]+)(?:\|[^\]]*)?\]\]", re.IGNORECASE)
_LINK_RE = re.compile(r"\[\[([^\[\]|#]+)(?:#[^\[\]|]*)?(?:\|[^\[\]]*)?\]\]")
_NS_PREFIXES = ("file:", "image:", "category:", "template:", "special:", "help:", "w:", "wikipedia:")


def extract_categories(wikitext: str) -> list[str]:
    """Categorías declaradas con ``[[Category:Nombre]]`` (sin duplicados, en orden)."""
    if not wikitext:
        return []
    seen: dict[str, None] = {}
    for cat in _CATEGORY_RE.findall(wikitext):
        cat = cat.strip()
        if cat:
            seen.setdefault(cat, None)
    return list(seen)


def extract_links(wikitext: str) -> list[str]:
    """Destinos de enlaces internos ``[[Destino|texto]]`` (sin ancla, sin duplicados).

    Excluye archivos, categorías, interwikis (``de:...``) y enlaces con prefijo de espacio
    de nombres.
    """
    if not wikitext:
        return []
    seen: dict[str, None] = {}
    for target in _LINK_RE.findall(wikitext):
        target = target.strip().replace("_", " ")
        low = target.lower()
        if not target or low.startswith(_NS_PREFIXES) or low.startswith(":"):
            continue
        if re.match(r"^[a-z]{2,3}(-[a-z]+)?:", low):  # interwiki
            continue
        seen.setdefault(target, None)
    return list(seen)


# --------------------------------------------------------------------------- #
# Tabla de personajes de un capítulo
# --------------------------------------------------------------------------- #

_TABLE_RE = re.compile(r"\{\|.*?\|\}", re.DOTALL)
_CHAR_ENTRY_RE = re.compile(r"^\*+\s*\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|[^\]]*)?\]\](.*)$")
_GROUP_RE = re.compile(r"^;\s*(?:\[\[([^\]|#]+)(?:\|[^\]]*)?\]\]|(.+))$")
_NOTE_RE = re.compile(r"\(([^()]*)\)")


def parse_char_table(table_text: str) -> list[dict]:
    """Interpreta una tabla ``CharTable`` y devuelve ``[{name, note, group}]``.

    ``note`` es la anotación entre paréntesis (``flashback``, ``cover``,
    ``corpse``...) en minúsculas, o cadena vacía si el personaje aparece "en presente".
    """
    out: list[dict] = []
    group = ""
    for raw_line in table_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        gm = _GROUP_RE.match(line)
        if gm:
            group = (gm.group(1) or gm.group(2) or "").strip()
            group = re.sub(r"\[\[|\]\]|'+", "", group)
            continue
        em = _CHAR_ENTRY_RE.match(line)
        if em:
            name = em.group(1).strip().replace("_", " ")
            rest = re.sub(r"'+", "", em.group(2))
            notes = [n.strip().lower() for n in _NOTE_RE.findall(rest) if n.strip()]
            out.append({"name": name, "note": ", ".join(notes), "group": group})
    return out


def extract_chapter_characters(wikitext: str) -> list[dict]:
    """Todos los personajes listados en las tablas ``CharTable`` de un capítulo."""
    if not wikitext:
        return []
    chars: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for table in _TABLE_RE.findall(wikitext):
        if "chartable" not in table[:200].lower() and "character" not in table[:200].lower():
            continue
        for entry in parse_char_table(table):
            key = (entry["name"], entry["note"])
            if key not in seen:
                seen.add(key)
                chars.append(entry)
    return chars


def _render_char_tables(text: str) -> str:
    """Sustituye cada CharTable por una línea de texto con los personajes."""

    def repl(m: re.Match) -> str:
        table = m.group(0)
        if "chartable" not in table[:200].lower() and "character" not in table[:200].lower():
            return "\n"  # otra tabla cualquiera: se descarta
        entries = parse_char_table(table)
        if not entries:
            return "\n"
        names = [e["name"] + (f" ({e['note']})" if e["note"] else "") for e in entries]
        return "\nCharacters: " + "; ".join(names) + "\n"

    return _TABLE_RE.sub(repl, text)


# --------------------------------------------------------------------------- #
# Plantillas
# --------------------------------------------------------------------------- #

_INNER_TEMPLATE_RE = re.compile(r"\{\{([^{}]*)\}\}", re.DOTALL)

# Plantillas cuyo primer argumento posicional es el texto visible.
_FIRST_ARG_TEMPLATES = {"nihongo", "w", "ruby", "wp", "tt", "lang", "nowrap", "small", "kana", "j"}
_TEMPLATE_LITERALS = {"b": "฿", "berry": "฿", "berries": "฿"}


def _template_to_text(match: re.Match) -> str:
    inner = match.group(1)
    parts = [p.strip() for p in inner.split("|")]
    name = parts[0].lower().replace("_", " ")
    args = parts[1:]
    if name in _TEMPLATE_LITERALS:
        return _TEMPLATE_LITERALS[name]
    if name in _FIRST_ARG_TEMPLATES:
        positional = [a for a in args if "=" not in a]
        return positional[0] if positional else ""
    return ""  # Qref, Sort, Navibox, WSJ Comment, etc.


def strip_templates(text: str) -> str:
    """Resuelve plantillas de dentro hacia fuera (máx. 8 niveles de anidamiento)."""
    for _ in range(8):
        new = _INNER_TEMPLATE_RE.sub(_template_to_text, text)
        if new == text:
            break
        text = new
    # Llaves huérfanas (plantillas mal cerradas)
    return text.replace("{{", "").replace("}}", "")


# --------------------------------------------------------------------------- #
# Limpieza general
# --------------------------------------------------------------------------- #

def _wikilink_to_text(match: re.Match) -> str:
    target = match.group(1)
    if "|" in target:
        return target.split("|")[-1].strip()
    return target.strip()


def clean_inline(text: str) -> str:
    """Limpieza ligera para valores de infobox (una línea, sin formato)."""
    if not text:
        return ""
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    text = re.sub(r"<ref[^>]*>.*?</ref>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<ref[^/>]*/>", "", text, flags=re.IGNORECASE)
    text = re.sub(r"<(br|hr)\s*/?>", "; ", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"\[\[([^\[\]]+)\]\]", _wikilink_to_text, text)
    text = strip_templates(text)
    text = re.sub(r"'{2,}", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip(" ;")


def clean_wikitext(text: str) -> str:
    """Wikitext -> Markdown estructurado, sin ruido de plantillas ni metadatos."""
    if not text:
        return ""

    # 1. Comentarios, referencias, galerías
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    text = re.sub(r"<ref[^>]*>.*?</ref>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<ref[^/>]*/>", "", text, flags=re.IGNORECASE)
    text = re.sub(r"<gallery[^>]*>.*?</gallery>", "", text, flags=re.DOTALL | re.IGNORECASE)

    # 2. Tabla de personajes -> línea de texto; resto de tablas fuera
    text = _render_char_tables(text)

    # 3. HTML restante
    text = re.sub(r"<(br|hr)\s*/?>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", "", text)

    # 4. Archivos, categorías e interwikis
    text = re.sub(
        r"\[\[(?:File|Image):[^\[\]]*(?:\[\[[^\[\]]*\]\][^\[\]]*)*\]\]", "", text, flags=re.IGNORECASE
    )
    text = re.sub(r"\[\[\s*Category\s*:[^\]]*\]\]", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^\[\[[a-z]{2,3}(?:-[a-z]+)?:[^\]]*\]\]\s*$", "", text, flags=re.MULTILINE)

    # 5. Enlaces internos y externos
    text = re.sub(r"\[\[([^\[\]]+)\]\]", _wikilink_to_text, text)
    text = re.sub(r"\[https?://[^\s\]]+\s+([^\]]+)\]", r"\1", text)
    text = re.sub(r"\[https?://[^\]]*\]", "", text)

    # 6. Plantillas (después de los enlaces: así los '|' de los enlaces no estorban)
    text = strip_templates(text)

    # 7. Formato
    text = re.sub(r"'''''(.*?)'''''", r"**_\1_**", text)
    text = re.sub(r"'''(.*?)'''", r"**\1**", text)
    text = re.sub(r"''(.*?)''", r"*\1*", text)
    for level, hashes in ((4, "####"), (3, "###"), (2, "##")):
        eq = "=" * level
        text = re.sub(rf"^{eq}\s*(.*?)\s*{eq}\s*$", rf"{hashes} \1", text, flags=re.MULTILINE)
    text = re.sub(r"__[A-Z]+__", "", text)

    # 8. Listas con sangría de wiki (:: / ;) y espacios
    text = re.sub(r"^:+\s*", "", text, flags=re.MULTILINE)
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.split("\n")]
    text = "\n".join(lines)
    text = re.sub(r"\(\s*\)", "", text)  # paréntesis vacíos que dejan las plantillas
    text = re.sub(r" +([,.;:])", r"\1", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# --------------------------------------------------------------------------- #
# Secciones
# --------------------------------------------------------------------------- #

_HEADING_RE = re.compile(r"^(#{2,4})\s+(.*\S)\s*$")


def split_sections(markdown: str) -> list[dict]:
    """Parte un Markdown en secciones ``[{level, heading, path, body}]``.

    La introducción (antes del primer encabezado) tiene ``heading == ""``.
    ``path`` es la ruta jerárquica ("Quick Reference > Chapter Notes").
    """
    sections: list[dict] = []
    stack: list[tuple[int, str]] = []
    cur = {"level": 1, "heading": "", "path": "", "lines": []}

    def flush() -> None:
        body = "\n".join(cur["lines"]).strip()
        if body or cur["heading"]:
            sections.append({k: cur[k] for k in ("level", "heading", "path")} | {"body": body})

    for line in markdown.splitlines():
        m = _HEADING_RE.match(line)
        if m:
            flush()
            level = len(m.group(1))
            heading = m.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, heading))
            cur = {"level": level, "heading": heading, "path": " > ".join(h for _, h in stack), "lines": []}
        else:
            cur["lines"].append(line)
    flush()
    return sections
