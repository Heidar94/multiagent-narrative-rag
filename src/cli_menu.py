"""Menú interactivo de ``python main.py generate -i`` (sin argumentos extra: pregunta lo que falta)."""
from __future__ import annotations

from datetime import datetime
from typing import Callable

from .agents.state import AGENT_ROLES

SYSTEM_NAMES = {"S0": "LLM solo", "S1": "RAG simple", "S2": "multi-agente"}


def _ask(prompt: str, default: str = "", read: Callable[[str], str] = input) -> str:
    suffix = f" [{default}]" if default else ""
    return (read(f"{prompt}{suffix}: ").strip() or default)


def _pick_many(options: list[str], answer: str) -> list[str]:
    """'1,3', '1 3' o '2-4' -> elementos de ``options`` (1-based); respuesta no válida -> []."""
    chosen: list[str] = []
    for tok in answer.replace(",", " ").split():
        lo, sep, hi = tok.partition("-")
        if not lo.isdigit() or (sep and not hi.isdigit()):
            return []
        a, b = int(lo), int(hi) if sep else int(lo)
        if not 1 <= a <= b <= len(options):
            return []
        for i in range(a, b + 1):
            if options[i - 1] not in chosen:
                chosen.append(options[i - 1])
    return chosen


def choose_systems(read: Callable[[str], str] = input, out: Callable[[str], None] = print) -> list[str]:
    systems = list(SYSTEM_NAMES)
    out("\n¿Qué sistemas quieres ejecutar?")
    for i, s in enumerate(systems, 1):
        out(f"  {i}) {s} — {SYSTEM_NAMES[s]}")
    out(f"  {len(systems) + 1}) Todos (S0 + S1 + S2)")
    while True:
        ans = _ask("Opción (varias separadas por coma, p. ej. 1,3)", str(len(systems) + 1), read)
        if ans == str(len(systems) + 1):
            return systems
        picked = _pick_many(systems, ans)
        if picked:
            return [s for s in systems if s in picked]
        out("  Opción no válida.")


def choose_profile(cfg: dict, read: Callable[[str], str] = input, out: Callable[[str], None] = print) -> str:
    names = list(cfg["llm"]["profiles"])
    default = cfg["llm"]["generator"]
    out("\nModelo general (S0, S1 y los agentes de S2):")
    for i, n in enumerate(names, 1):
        out(f"  {i}) {n}  ({cfg['llm']['profiles'][n]['model']}){'  <- por defecto' if n == default else ''}")
    while True:
        ans = _ask("Número o nombre del perfil", default, read)
        if ans in names:
            return ans
        if ans.isdigit() and 1 <= int(ans) <= len(names):
            return names[int(ans) - 1]
        out("  Perfil no válido.")


def choose_role_profiles(cfg: dict, base: str, read: Callable[[str], str] = input,
                         out: Callable[[str], None] = print) -> dict:
    """Modelo propio opcional por agente de S2 (Enter = el modelo general)."""
    if _ask("\n¿Usar otro modelo para algún agente de S2? (s/N)", "n", read).lower() not in ("s", "si", "sí", "y"):
        return {}
    names = list(cfg["llm"]["profiles"])
    out(f"Perfiles: {', '.join(names)}. Enter = {base}.")
    roles: dict = {}
    for role in AGENT_ROLES:
        while True:
            ans = _ask(f"  Modelo para {role}", base, read)
            if ans in names:
                break
            out("    Perfil no válido.")
        if ans != base:
            roles[role] = ans
    return roles


def choose_scenarios(all_ids: list[str], read: Callable[[str], str] = input,
                     out: Callable[[str], None] = print) -> list[str] | None:
    """None = todos los escenarios."""
    out("\nEscenarios:")
    out("  1) Todos")
    out("  2) Elegir de la lista")
    out("  3) Solo los primeros N")
    while True:
        ans = _ask("Opción", "1", read)
        if ans == "1":
            return None
        if ans == "2":
            for i, sid in enumerate(all_ids, 1):
                out(f"    {i}) {sid}")
            picked = _pick_many(all_ids, _ask("Números (p. ej. 1,4,7)", "", read))
            if picked:
                return picked
            out("  Selección no válida.")
        elif ans == "3":
            n = _ask("¿Cuántos?", "1", read)
            if n.isdigit() and int(n) >= 1:
                return all_ids[: int(n)]
            out("  Número no válido.")
        else:
            out("  Opción no válida.")


def interactive_generate(cfg: dict, scenarios_all: list[dict], read: Callable[[str], str] = input,
                         out: Callable[[str], None] = print) -> dict | None:
    """Pregunta qué generar. Devuelve los parámetros de ``generate`` o ``None`` si se cancela."""
    systems = choose_systems(read, out)
    profile = choose_profile(cfg, read, out)
    roles = choose_role_profiles(cfg, profile, read, out) if "S2" in systems else {}
    only = choose_scenarios([s["id"] for s in scenarios_all], read, out)
    backend = _ask("\nBase vectorial (memory/chroma/qdrant)", cfg["retrieval"]["backend"], read)
    run = _ask("Nombre de la ejecución (carpeta en results/)", f"run_{datetime.now():%Y%m%d_%H%M}", read)
    params = {"run": run, "systems": systems, "profile": profile, "backend": backend,
              "scenarios": only, "role_profiles": roles}
    out("\nResumen:")
    out(f"  sistemas   : {' '.join(systems)}")
    out(f"  modelo     : {profile}" + "".join(f"  ({r}: {p})" for r, p in roles.items()))
    out(f"  escenarios : {'todos' if only is None else ', '.join(only)}")
    out(f"  backend    : {backend}   carpeta: results/{run}")
    if _ask("¿Lanzar? (S/n)", "s", read).lower() not in ("s", "si", "sí", "y"):
        return None
    return params
