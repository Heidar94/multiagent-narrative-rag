"""Agentes 2 y 3 — Planificador (LLM) y Verificador del plan (código determinista)."""
from __future__ import annotations

from functools import partial
from typing import Any

from ..llm.client import LLMError
from .facts import attach_kg_facts
from .state import Deps, PipelineState, dossier_to_text, load_prompt, render


def validate_plan(obj: Any, beats_range: tuple[int, int] = (3, 5)) -> dict:
    """Valida y normaliza el JSON del plan. Lanza ``ValueError`` con un mensaje útil para el LLM.

    ``beats_range`` es lo que se le pide al modelo (el mensaje de error lo repite); se aceptan algunos más
    o menos para no rechazar un plan razonable por un beat de diferencia.
    """
    if not isinstance(obj, dict):
        raise ValueError("el plan debe ser un objeto JSON")
    beats = obj.get("beats")
    if not isinstance(beats, list) or not (2 <= len(beats) <= max(12, beats_range[1])):
        raise ValueError(f"'beats' debe ser una lista de {beats_range[0]} a {beats_range[1]} elementos")
    clean_beats = []
    for i, b in enumerate(beats, start=1):
        if not isinstance(b, dict) or not str(b.get("resumen", "")).strip():
            raise ValueError(f"el beat {i} necesita un campo 'resumen' no vacío")
        chars = b.get("personajes", [])
        if not isinstance(chars, list) or not all(isinstance(c, str) for c in chars):
            raise ValueError(f"'personajes' del beat {i} debe ser una lista de cadenas")
        timeline = str(b.get("linea_temporal", "presente")).lower().strip()
        if timeline not in ("presente", "flashback"):
            raise ValueError(f"'linea_temporal' del beat {i} debe ser 'presente' o 'flashback'")
        claims = []
        for c in b.get("afirmaciones", []) or []:
            if isinstance(c, dict) and c.get("personaje") and c.get("organizacion"):
                claims.append({"personaje": str(c["personaje"]), "organizacion": str(c["organizacion"])})
        clean_beats.append({
            "id": b.get("id", i),
            "resumen": str(b["resumen"]).strip(),
            "ubicacion": str(b.get("ubicacion", "")).strip(),
            "linea_temporal": timeline,
            "personajes": [c.strip() for c in chars if c.strip()],
            "afirmaciones": claims,
            "vinetas": [str(v) for v in (b.get("vinetas") or [])][:6],
        })
    return {"titulo": str(obj.get("titulo", "Sin título")).strip(), "beats": clean_beats}


def format_feedback(issues: list[dict]) -> str:
    if not issues:
        return ""
    lines = "\n".join(f"- {i['message']}" for i in issues)
    return f"\n## CORRECCIONES OBLIGATORIAS (el plan anterior las incumplía)\n{lines}\n"


def plan_to_text(plan: dict) -> str:
    out = [f"## PLAN DEL CAPÍTULO: {plan['titulo']}"]
    for b in plan["beats"]:
        who = ", ".join(b["personajes"]) or "—"
        out.append(f"{b['id']}. [{b['linea_temporal'].upper()}] {b['resumen']} (lugar: {b['ubicacion'] or '—'}; personajes: {who})")
        for v in b["vinetas"]:
            out.append(f"   - Viñeta clave: {v}")
    return "\n".join(out)


def run_planificador(state: PipelineState, deps: Deps) -> dict:
    feedback = format_feedback([i for i in state.get("plan_issues", []) if i["severity"] == "error"])
    gen = deps.cfg.get("generation", {})
    beats_range = (gen.get("beats_min", 3), gen.get("beats_max", 5))
    prompt = render(load_prompt("planificador", deps.prompts_dir), corte=state["chapter_cut"],
                    premisa=state["premise"], dossier=dossier_to_text(state["dossier"]), feedback=feedback,
                    beats_min=beats_range[0], beats_max=beats_range[1],
                    longitud="largo" if beats_range[1] > 5 else "corto")
    try:
        plan = deps.llm_for("planificador").chat_json([{"role": "user", "content": prompt}],
                                                      validator=partial(validate_plan, beats_range=beats_range),
                                                      temperature=0.6)
    except (LLMError, ValueError) as e:
        # Un plan que no sale en JSON válido no debe tirar abajo el capítulo (pasó con Qwen en `enies_01`): se
        # sigue con un plan de un solo beat construido con la premisa y queda anotado en el informe.
        plan = {"titulo": "Sin título", "beats": [{
            "id": 1, "resumen": state["premise"], "ubicacion": "", "linea_temporal": "presente",
            "personajes": list(state.get("character_hints", [])), "afirmaciones": [], "vinetas": []}]}
        history = list(state.get("history", []))
        history.append({"step": "planificador_fallback", "error": str(e)[:300]})
        return {"plan": plan, "history": history}
    return {"plan": plan}


def run_verificador_plan(state: PipelineState, deps: Deps) -> dict:
    """Comprueba el plan contra el grafo: muertos, no debutados y afiliaciones. Sin LLM."""
    chapter = state["chapter_cut"]
    issues: list[dict] = []
    for beat in state["plan"]["beats"]:
        flash = beat["linea_temporal"] == "flashback"
        for it in deps.kg.check_entities(beat["personajes"], chapter, flashback=flash):
            issues.append({**it, "beat": beat["id"]})
        for claim in beat["afirmaciones"]:
            it = deps.kg.check_affiliation(claim["personaje"], claim["organizacion"])
            if it:
                issues.append({**it, "beat": beat["id"]})
    # Los personajes del plan que el Archivista no vio entran en el dossier (estado exacto en N):
    # así el Guionista y el Revisor también los ven, con sus hechos inmutables.
    dossier = dict(state["dossier"])
    known = {e["name"] for e in dossier.get("entities", [])}
    extra = []
    for beat in state["plan"]["beats"]:
        for name in beat["personajes"]:
            fact = deps.kg.lookup(name, chapter)
            if fact and fact["name"] not in known:
                known.add(fact["name"])
                extra.append(fact)
    dossier["entities"] = list(dossier.get("entities", [])) + extra
    if extra:  # los personajes nuevos del plan también traen su muerte y su historia compartida
        attach_kg_facts(dossier, deps.kg, deps.summaries, chapter, deps.agent_cfg)
    revisions = state.get("plan_revisions", 0)
    errors = [i for i in issues if i["severity"] == "error"]
    history = list(state.get("history", []))
    history.append({"step": "verificador_plan", "errors": len(errors), "warnings": len(issues) - len(errors),
                    "issues": [i["message"] for i in issues]})
    return {"plan_issues": issues, "plan_revisions": revisions + (1 if errors else 0), "history": history,
            "dossier": dossier}


def route_after_plan_check(state: PipelineState, max_revisions: int) -> str:
    """Arista condicional: vuelve al Planificador si hay errores y quedan vueltas."""
    has_errors = any(i["severity"] == "error" for i in state.get("plan_issues", []))
    return "planificador" if has_errors and state.get("plan_revisions", 0) <= max_revisions else "guionista"
