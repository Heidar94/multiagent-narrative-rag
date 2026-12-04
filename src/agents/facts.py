"""Hechos del canon que se añaden al dossier por CÓDIGO (sin LLM), a partir del grafo y de los resúmenes.

* ``attach_death_facts``: para cada personaje fallecido en el corte, el resumen oficial de su capítulo de muerte
  (cómo y quién), para que el Guionista y el Revisor no inventen la escena.
* ``attach_relations``: para los pares de personajes del dossier que ya han coincidido en el canon, el capítulo del primer
  y del último encuentro y el resumen del primero, para no presentar como desconocidos a quienes ya se conocen.
"""
from __future__ import annotations

from itertools import combinations


def _summary(summaries: dict, chapter: int) -> dict | None:
    s = summaries.get(chapter) or summaries.get(str(chapter))
    return s if s and s.get("short") else None


def attach_death_facts(dossier: dict, summaries: dict, chapter: int, follow: int = 1) -> dict:
    """``dossier["death_facts"] = {nombre: [{chapter, title, short}, ...]}`` (capítulo de muerte y los ``follow`` siguientes)."""
    facts: dict[str, list[dict]] = {}
    for e in dossier.get("entities", []):
        if e.get("type") != "character" or e.get("status_at_cut") != "dead" or not e.get("death_chapter"):
            continue
        items = []
        for n in range(e["death_chapter"], min(e["death_chapter"] + follow, chapter) + 1):
            s = _summary(summaries, n)
            if s:
                items.append({"chapter": n, "title": s.get("title", ""), "short": s["short"],
                              "estimated": e.get("death_source") == "heuristic"})
        if items:
            facts[e["name"]] = items
    dossier["death_facts"] = facts
    return dossier


def attach_relations(dossier: dict, kg, summaries: dict, chapter: int, max_pairs: int = 6,
                     max_count: int = 100) -> dict:
    """``dossier["relations"]``: pares de personajes con apariciones conjuntas hasta el corte (los más frecuentes).

    Se omiten los pares con más de ``max_count`` capítulos juntos (compañeros de tripulación: ya se sabe que se conocen
    y llenarían el dossier de ruido).
    """
    names = [e["name"] for e in dossier.get("entities", [])
             if e.get("type") == "character" and e.get("status_at_cut") != "not_debuted"]
    found = []
    for a, b in combinations(names, 2):
        info = kg.co_appearance(a, b, chapter)
        if info and info["count"] <= max_count:
            found.append({"a": a, "b": b, **info})
    found.sort(key=lambda r: (-r["count"], r["first"]))
    out = []
    for r in found[:max_pairs]:
        s = _summary(summaries, r["first"])
        out.append({**r, "first_title": (s or {}).get("title", ""), "first_short": (s or {}).get("short", "")})
    dossier["relations"] = out
    return dossier


def attach_kg_facts(dossier: dict, kg, summaries: dict, chapter: int, cfg: dict | None = None) -> dict:
    """Recalcula todos los hechos derivados del grafo (se llama cada vez que cambian las entidades del dossier)."""
    cfg = cfg or {}
    if not cfg.get("kg_facts", True):  # desactivable para medir su efecto (ablación)
        dossier["death_facts"], dossier["relations"] = {}, []
        return dossier
    attach_death_facts(dossier, summaries, chapter)
    attach_relations(dossier, kg, summaries, chapter, cfg.get("max_relations", 6), cfg.get("relations_max_count", 100))
    return dossier
