"""Consultas deterministas sobre el grafo (la parte "verificable" del sistema)."""
from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import networkx as nx

from .build_graph import load_graph

_SPANISH_STOP = {
    "El", "La", "Los", "Las", "Un", "Una", "Y", "En", "De", "Pero", "Con", "Sin", "Por", "Para", "Que",
    "Sol", "Mar", "Rey", "Rosa", "Luna", "Hermano", "Padre", "Madre", "Gran", "Cap", "Escena", "Viñeta",
}
_DERIVED_MIN_LEN = 4
_MIN_ALIAS_LEN = 3


class KnowledgeGraph:
    """Envoltorio de ``networkx.MultiDiGraph`` con resolución de alias y comprobaciones temporales."""

    def __init__(self, g: nx.MultiDiGraph):
        self.g = g
        self._alias: dict[str, set[str]] = defaultdict(set)
        self._build_alias_index()
        self._mention_re: re.Pattern | None = None
        self._mention_map: dict[str, str] = {}

    # ------------------------------------------------------------------ factory
    @classmethod
    def load(cls, path: str | Path) -> "KnowledgeGraph":
        return cls(load_graph(path))

    # ------------------------------------------------------------------ alias
    def _entities(self):
        for n, d in self.g.nodes(data=True):
            if d.get("type") in ("character", "organization"):
                yield n, d

    def _build_alias_index(self) -> None:
        owners: dict[str, set[str]] = defaultdict(set)
        for n, d in self._entities():
            names = {n, *d.get("aliases", []), *d.get("redirects", [])}
            for name in names:
                owners[name.lower()].add(n)
        for n, d in self._entities():
            if d["type"] == "character":
                last = n.split()[-1] if " " in n else ""
                if len(last) >= _DERIVED_MIN_LEN and last not in _SPANISH_STOP:
                    owners[last.lower()].add(n)  # "Luffy" <- "Monkey D. Luffy"
        # Un título exacto gana siempre sobre alias de otros nodos
        for n, _ in self._entities():
            owners[n.lower()] = {n}
        self._alias = owners

    def resolve(self, name: str) -> str | None:
        """Nombre/alias -> nodo canónico. ``None`` si es desconocido o ambiguo."""
        if not name:
            return None
        key = re.sub(r"\s*\([^)]*\)\s*$", "", name).strip().lower()
        cands = self._alias.get(key) or self._alias.get(name.strip().lower())
        if not cands:
            return None
        if len(cands) == 1:
            return next(iter(cands))
        chars = [c for c in cands if self.g.nodes[c].get("type") == "character"]
        return chars[0] if len(chars) == 1 else None

    def node(self, name: str) -> dict | None:
        n = self.resolve(name)
        return self.g.nodes[n] if n else None

    def is_character(self, name: str) -> bool:
        n = self.resolve(name)
        return bool(n) and self.g.nodes[n]["type"] == "character"

    # ------------------------------------------------------------------ estado temporal
    def debuted(self, name: str, chapter: int) -> bool | None:
        node = self.node(name)
        if not node or node.get("debut_chapter") is None:
            return None
        return node["debut_chapter"] <= chapter

    def status_at(self, name: str, chapter: int) -> str:
        """``alive | dead | unknown | not_debuted | unknown_entity`` al terminar el capítulo N."""
        node = self.node(name)
        if node is None or node.get("type") != "character":
            return "unknown_entity"
        if node.get("debut_chapter") is not None and node["debut_chapter"] > chapter:
            return "not_debuted"
        if node["status"] == "deceased" and node.get("death_chapter") is not None and chapter >= node["death_chapter"]:
            return "dead"
        if node["status"] == "unknown":
            return "unknown"
        return "alive"

    def affiliations(self, name: str) -> list[dict]:
        n = self.resolve(name)
        if not n:
            return []
        return [{"organization": v, "former": d.get("former", False)}
                for _, v, d in self.g.out_edges(n, data=True) if d.get("relation") == "affiliated_with"]

    def membership(self, name: str, org: str) -> str:
        """``member | former | none | unknown`` (``unknown`` si no se reconoce alguna entidad)."""
        n, o = self.resolve(name), self.resolve(org)
        if not n or not o:
            return "unknown"
        for aff in self.affiliations(n):
            if aff["organization"] == o:
                return "former" if aff["former"] else "member"
        return "none"

    def chapter_info(self, number: int) -> dict | None:
        key = f"Chapter {number}"
        return dict(self.g.nodes[key]) if key in self.g else None

    def characters_in_chapter(self, number: int, only_present: bool = False) -> list[str]:
        from ..data.infobox import is_present_note

        key = f"Chapter {number}"
        if key not in self.g:
            return []
        out = []
        for u, _, d in self.g.in_edges(key, data=True):
            if d.get("relation") == "appears_in" and (not only_present or is_present_note(d.get("note", ""))):
                out.append(u)
        return out

    def co_appearance(self, a: str, b: str, chapter: int) -> dict | None:
        """Apariciones conjuntas (en presente) de dos personajes hasta el capítulo N: primera, última y nº de capítulos."""
        na, nb = self.resolve(a), self.resolve(b)
        if not na or not nb or na == nb:
            return None
        chs = self.g.graph.get("co_appearance", {}).get(tuple(sorted((na, nb))))
        chs = [c for c in (chs or []) if c <= chapter]
        return {"first": chs[0], "last": chs[-1], "count": len(chs)} if chs else None

    def lookup(self, name: str, chapter: int) -> dict | None:
        """Ficha de hechos exactos de un personaje en el capítulo de corte N."""
        n = self.resolve(name)
        if not n:
            return None
        d = self.g.nodes[n]
        if d.get("type") != "character":
            return {"name": n, "type": d.get("type")}
        affs = self.affiliations(n)
        return {
            "name": n,
            "type": "character",
            "status_at_cut": self.status_at(n, chapter),
            "debut_chapter": d.get("debut_chapter"),
            "death_chapter": d.get("death_chapter") if d.get("status") == "deceased" else None,
            "death_source": d.get("death_source") if d.get("status") == "deceased" else None,
            "last_seen_present": d.get("last_present_chapter"),
            "affiliations": [a["organization"] for a in affs if not a["former"]],
            "former_affiliations": [a["organization"] for a in affs if a["former"]],
            "occupations": d.get("occupations", []),
            "epithet": d.get("epithet", ""),
        }

    # ------------------------------------------------------------------ menciones en texto
    def _ensure_mention_index(self) -> None:
        if self._mention_re is not None:
            return
        mapping: dict[str, str] = {}
        for alias, owners in self._alias.items():
            if len(alias) < _MIN_ALIAS_LEN:
                continue
            chars = [o for o in owners if self.g.nodes[o]["type"] == "character"]
            if len(owners) == 1:
                target = next(iter(owners))
            elif len(chars) == 1:
                target = chars[0]
            else:
                continue
            if self.g.nodes[target]["type"] != "character":
                continue
            mapping[alias] = target
        # Se casa con la capitalización original: se reconstruye desde los nombres reales
        surface: dict[str, str] = {}
        for n, d in self._entities():
            if d["type"] != "character":
                continue
            forms = {n, *d.get("aliases", []), *d.get("redirects", [])}
            if " " in n:
                forms.add(n.split()[-1])
            for form in forms:
                form = re.sub(r"\s*\([^)]*\)\s*$", "", form).strip()
                if (len(form) >= _MIN_ALIAS_LEN and form[0].isupper() and form not in _SPANISH_STOP
                        and mapping.get(form.lower()) == n):
                    surface[form] = n
        self._mention_map = surface
        if surface:
            pattern = "|".join(re.escape(s) for s in sorted(surface, key=len, reverse=True))
            self._mention_re = re.compile(r"(?<![\w])(" + pattern + r")(?![\w])")
        else:
            self._mention_re = re.compile(r"(?!x)x")

    def find_mentions(self, text: str) -> list[tuple[str, str]]:
        """``[(forma_en_el_texto, personaje_canónico)]`` sin repeticiones de personaje."""
        self._ensure_mention_index()
        seen: dict[str, str] = {}
        for m in self._mention_re.finditer(text or ""):
            node = self._mention_map[m.group(1)]
            seen.setdefault(node, m.group(1))
        return [(form, node) for node, form in seen.items()]

    # ------------------------------------------------------------------ comprobaciones
    def check_entities(self, names: list[str], chapter: int, flashback: bool = False) -> list[dict]:
        """Problemas de los personajes que PARTICIPAN en una escena situada tras el capítulo N."""
        issues: list[dict] = []
        for name in names:
            status = self.status_at(name, chapter)
            canon = self.resolve(name) or name
            if status == "unknown_entity":
                issues.append({"type": "unknown_entity", "entity": name, "severity": "warning",
                               "message": f"'{name}' no existe en el grafo (¿personaje inventado o alias no reconocido?)."})
            elif status == "not_debuted" and not flashback:
                d = self.g.nodes[canon]["debut_chapter"]
                issues.append({"type": "not_debuted", "entity": canon, "severity": "error",
                               "message": f"{canon} no debuta hasta el capítulo {d} (corte N={chapter})."})
            elif status == "dead" and not flashback:
                d = self.g.nodes[canon]["death_chapter"]
                issues.append({"type": "dead", "entity": canon, "severity": "error",
                               "message": f"{canon} está muerto en el capítulo {chapter} (muere en el {d}); "
                                          "solo puede aparecer en un flashback."})
        return issues

    def check_affiliation(self, name: str, org: str) -> dict | None:
        m = self.membership(name, org)
        if m == "none":
            n, o = self.resolve(name), self.resolve(org)
            current = [a["organization"] for a in self.affiliations(n) if not a["former"]]
            return {"type": "affiliation", "entity": n, "severity": "error",
                    "message": f"{n} no pertenece a {o}. Afiliaciones actuales: {', '.join(current) or 'ninguna registrada'}."}
        if m == "former":
            n, o = self.resolve(name), self.resolve(org)
            return {"type": "affiliation", "entity": n, "severity": "warning",
                    "message": f"{n} fue miembro de {o} pero ya no lo es."}
        return None
