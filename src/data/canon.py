"""Filtro de canon y clasificación del tipo de página."""
from __future__ import annotations

import re

_EPISODE_RE = re.compile(r"^Episode \d+", re.IGNORECASE)
_CHAPTER_RE = re.compile(r"^Chapter \d+$")
_VOLUME_RE = re.compile(r"^Volume \d+$")
_NONCANON_CAT = re.compile(r"^non-?canon", re.IGNORECASE)
_MERCH_CAT = re.compile(r"merchandise", re.IGNORECASE)
_NONCANON_TITLE = re.compile(r"non-?canon|\(movie\)|\(anime\)", re.IGNORECASE)
# Un personaje canon puede llevar categorías sueltas "Non-Canon X" (p. ej. Zoro: "Non-Canon
# First Mates" por un rol que solo ocurre en el anime). Una página es no-canon cuando la
# mayoría de sus categorías lo son.
NON_CANON_RATIO = 0.5


def canon_status(title: str, categories: list[str]) -> tuple[bool, str]:
    """``(es_canon, motivo_de_exclusión)``. El motivo es ``""`` si es canon."""
    if _EPISODE_RE.match(title):
        return False, "episode"
    if _NONCANON_TITLE.search(title):
        return False, "non_canon_title"
    if any(_MERCH_CAT.search(c) for c in categories):
        return False, "merchandise"
    if categories:
        nc = sum(1 for c in categories if _NONCANON_CAT.match(c))
        if nc / len(categories) >= NON_CANON_RATIO:
            return False, "non_canon_category"
    return True, ""


def classify_page(title: str, has_char_box: bool, has_arc_box: bool, has_chapter_box: bool) -> str:
    """Tipo de página: ``chapter | arc | volume | character | subpage | other``."""
    if _CHAPTER_RE.match(title):
        return "chapter"
    if has_arc_box:
        return "arc"
    if _VOLUME_RE.match(title):
        return "volume"
    if has_char_box:
        return "character"
    if "/" in title:
        return "subpage"
    return "other"
