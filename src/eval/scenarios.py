"""Validación de escenarios de evaluación contra el grafo de conocimiento.

Un escenario es la ENTRADA del experimento: ``{id, arco, capitulo_corte, personajes, premisa}``.
Cada historia (salida) se genera para un escenario con un sistema (S0/S1/S2) y un modelo.
"""
from __future__ import annotations

from ..kg.queries import KnowledgeGraph


def validate_scenario(sc: dict, kg: KnowledgeGraph) -> list[str]:
    """Problemas del escenario ('' si ninguno): corte inexistente, personajes desconocidos,
    no debutados o muertos en el capítulo de corte."""
    problems: list[str] = []
    cut = int(sc["capitulo_corte"])
    info = kg.chapter_info(cut)
    if info is None:
        return [f"el capítulo de corte {cut} no existe en el grafo"]
    allowed_dead = set(sc.get("permitidos_muertos", []))
    for name in sc.get("personajes", []):
        status = kg.status_at(name, cut)
        if status == "unknown_entity":
            problems.append(f"personaje desconocido: {name}")
        elif status == "not_debuted":
            problems.append(f"{name} aún no ha debutado en el capítulo {cut}")
        elif status == "dead" and name not in allowed_dead:
            problems.append(f"{name} está muerto en el capítulo {cut}")
    if not sc.get("premisa", "").strip():
        problems.append("premisa vacía")
    return problems


def validate_all(scenarios: list[dict], kg: KnowledgeGraph) -> dict[str, list[str]]:
    return {sc["id"]: validate_scenario(sc, kg) for sc in scenarios}
