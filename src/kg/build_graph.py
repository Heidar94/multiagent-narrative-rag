"""Construcción del grafo de conocimiento (NetworkX) SIN LLM.

Fuentes: infoboxes (estado, debut, afiliaciones), tablas de personajes de los capítulos
(apariciones y su anotación) y redirecciones de la wiki (alias).

Nodos
  * ``character``: status, debut_chapter, last_present_chapter, death_chapter, aliases, ...
  * ``organization``: creados a partir de las afiliaciones.
  * ``chapter``: number, title, arc.
Aristas
  * character --appears_in--> chapter   (note: flashback/cover/corpse/...)
  * character --affiliated_with--> organization   (former: bool)
Atributo del grafo
  * ``co_appearance``: {(personaje_a, personaje_b): [capítulos en que aparecen juntos en presente]} (a < b).

``death_chapter`` (importante para las comprobaciones temporales):
  el infobox solo da el estado *actual* (spoiler respecto a N). Si el estado es
  ``deceased`` se estima como el final de la primera racha de apariciones "en presente"
  (sin anotación de flashback, portada, cadáver...; ver ``first_run_end``) o 0 si nunca lo hace (muerto antes de la
  historia). ``kg_overrides.yaml`` permite fijar valores a mano.
Semántica: un personaje está muerto al terminar el capítulo N si ``N >= death_chapter``.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import networkx as nx
import yaml

from ..data.infobox import is_present_note


def _canonical(title: str, redirects_ci: dict[str, str]) -> str:
    return redirects_ci.get(title.lower(), title)


DEATH_RUN_GAP = 60  # capítulos de silencio que cortan la "primera racha" de apariciones


def first_run_end(chapters: list[int], gap: int = DEATH_RUN_GAP) -> int:
    """Último capítulo de la primera racha continua de apariciones (huecos <= ``gap``).

    Los personajes muertos reaparecen en flashbacks lejanos que la wiki no siempre anota;
    esas apariciones tardías forman rachas separadas y no deben contar como "vivo".
    """
    chapters = sorted(chapters)
    end = chapters[0]
    for c in chapters[1:]:
        if c - end > gap:
            break
        end = c
    return end


def load_overrides(path: str | Path | None) -> dict:
    if path and Path(path).exists():
        with open(path, encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def co_appearances(chapters: list[dict], char_titles: set[str], redirects_ci: dict[str, str]) -> dict[tuple[str, str], list[int]]:
    """Capítulos en los que dos personajes aparecen "en presente" a la vez (sin flashbacks ni portadas).

    Es una aproximación a "se conocen": coincidir en un capítulo no prueba que hayan hablado.
    """
    from itertools import combinations

    pairs: dict[tuple[str, str], list[int]] = {}
    for a in sorted(chapters, key=lambda c: c["chapter"]):
        here = sorted({_canonical(ch["name"], redirects_ci) for ch in a.get("characters", [])
                       if is_present_note(ch["note"])} & char_titles)
        for pair in combinations(here, 2):
            pairs.setdefault(pair, []).append(a["chapter"])
    return pairs


def build_graph(
    articles: list[dict],
    redirects: dict[str, str] | None = None,
    overrides: dict | None = None,
) -> nx.MultiDiGraph:
    redirects = redirects or {}
    overrides = overrides or {}
    redirects_ci = {k.lower(): v for k, v in redirects.items()}
    g = nx.MultiDiGraph()
    by_title = {a["title"]: a for a in articles if a["canon"]}

    # --- capítulos -----------------------------------------------------------------
    chapters = [a for a in by_title.values() if a["kind"] == "chapter" and a["chapter"]]
    for a in chapters:
        g.add_node(f"Chapter {a['chapter']}", type="chapter", number=a["chapter"],
                   title=a.get("chapter_title") or "", arc=a.get("arc") or "")

    # --- personajes ------------------------------------------------------------------
    char_titles = {t for t, a in by_title.items() if a["kind"] == "character"}
    for t in char_titles:
        box = by_title[t].get("infobox") or {}
        g.add_node(t, type="character", status=box.get("status", "alive"),
                   debut_chapter=box.get("debut_chapter"), aliases=list(box.get("aliases", [])),
                   occupations=list(box.get("occupations", [])), epithet=box.get("epithet", ""),
                   last_present_chapter=None, death_chapter=None, first_appearance=None)

    # --- apariciones -------------------------------------------------------------------
    present: dict[str, list[int]] = {}
    corpse: dict[str, list[int]] = {}
    seen_any: dict[str, list[int]] = {}
    for a in chapters:
        n = a["chapter"]
        for ch in a.get("characters", []):
            name = _canonical(ch["name"], redirects_ci)
            if name not in char_titles:
                continue
            g.add_edge(name, f"Chapter {n}", key=f"app{n}", relation="appears_in", note=ch["note"], group=ch.get("group", ""))
            seen_any.setdefault(name, []).append(n)
            if is_present_note(ch["note"]):
                present.setdefault(name, []).append(n)
            elif any(w in ch["note"] for w in ("corpse", "body", "remains", "skeleton")):
                corpse.setdefault(name, []).append(n)

    death_over = (overrides.get("death_chapter") or {})
    debut_over = (overrides.get("debut_chapter") or {})
    for t in char_titles:
        node = g.nodes[t]
        if seen_any.get(t):
            node["first_appearance"] = min(seen_any[t])
        if present.get(t):
            node["last_present_chapter"] = max(present[t])
        if node["debut_chapter"] is None:
            node["debut_chapter"] = node["first_appearance"]
        if t in debut_over:
            node["debut_chapter"] = int(debut_over[t])
        if t in death_over:
            node["status"] = "deceased"
            node["death_chapter"] = int(death_over[t])
            node["death_source"] = "override"
        elif node["status"] == "deceased":
            node["death_source"] = "heuristic"
            if present.get(t):
                node["death_chapter"] = first_run_end(present[t])
            elif corpse.get(t):
                node["death_chapter"] = min(corpse[t])
            else:
                node["death_chapter"] = 0  # muerto antes de que empiece la historia

    # --- afiliaciones --------------------------------------------------------------------
    for t in char_titles:
        box = by_title[t].get("infobox") or {}
        for aff in box.get("affiliations", []):
            org = _canonical(aff["name"], redirects_ci)
            if org not in g:
                g.add_node(org, type="organization")
            elif g.nodes[org].get("type") == "chapter":
                continue
            g.add_edge(t, org, key=f"aff:{org}", relation="affiliated_with", former=bool(aff["former"]))

    # --- alias desde redirecciones --------------------------------------------------------
    for alias, target in redirects.items():
        target = _canonical(target, redirects_ci)
        if target in g and g.nodes[target].get("type") in ("character", "organization"):
            g.nodes[target].setdefault("redirects", []).append(alias)

    g.graph["co_appearance"] = co_appearances(chapters, char_titles, redirects_ci)
    g.graph["max_chapter"] = max((a["chapter"] for a in chapters), default=0)
    return g


def save_graph(g: nx.MultiDiGraph, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(g, f)
    # Copia legible (sin las aristas de aparición, que son decenas de miles)
    slim = {
        "nodes": {n: d for n, d in g.nodes(data=True) if d.get("type") != "chapter"},
        "affiliations": [(u, v, d.get("former")) for u, v, d in g.edges(data=True) if d["relation"] == "affiliated_with"],
    }
    with open(path.with_suffix(".json"), "w", encoding="utf-8") as f:
        json.dump(slim, f, ensure_ascii=False)


def load_graph(path: str | Path) -> nx.MultiDiGraph:
    with open(path, "rb") as f:
        return pickle.load(f)
