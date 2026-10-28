"""Agente 5 — Revisor: (a) continuidad (código + LLM) y (b) voz/estilo (LLM).

Devuelve ``review`` con ``approved``, ``issues`` (continuidad, obligatorias) y ``suggestions``
(estilo). Solo la continuidad y los fallos de estilo por encima del umbral reabren al Guionista.
"""
from __future__ import annotations

from typing import Any

from ..eval.kg_checks import check_script
from .script_format import looks_like_script
from .state import Deps, PipelineState, dossier_to_text, load_prompt, render, voices_to_text

STYLE_ITEMS = ["formato_guion", "alivio_comico", "dialogos_breves", "onomatopeyas",
               "voces_distintas", "gancho_final", "espanol_correcto"]


def _validate_contradictions(obj: Any) -> list[dict]:
    if not isinstance(obj, dict) or not isinstance(obj.get("contradicciones"), list):
        raise ValueError("falta la lista 'contradicciones'")
    out = []
    for c in obj["contradicciones"]:
        if isinstance(c, dict) and c.get("motivo"):
            sev = str(c.get("severidad", "media")).lower()
            out.append({"cita": str(c.get("cita", ""))[:300], "motivo": str(c["motivo"])[:400],
                        "severidad": sev if sev in ("alta", "media", "baja") else "media"})
    return out


def _validate_style(obj: Any) -> dict:
    if not isinstance(obj, dict) or not isinstance(obj.get("items"), dict):
        raise ValueError("falta el objeto 'items'")
    items = {k: bool(obj["items"].get(k, False)) for k in STYLE_ITEMS}
    return {"items": items, "sugerencias": [str(s) for s in (obj.get("sugerencias") or [])][:4]}


def run_revisor(state: PipelineState, deps: Deps) -> dict:
    chapter = state["chapter_cut"]
    script = state["script"]
    cfg = deps.agent_cfg
    issues: list[dict] = []

    # (a1) Continuidad por código (determinista)
    if not looks_like_script(script):
        issues.append({"type": "formato", "severity": "error",
                       "message": "El texto no sigue el formato de guion (faltan encabezados '## Escena N — Lugar [PRESENTE]')."})
    code = check_script(script, deps.kg, chapter)
    for e in code["errors"]:
        issues.append({"type": e["type"], "severity": "error", "message": e["message"]})

    # (a2) Continuidad por LLM (contradicciones con los hechos recuperados)
    context = dossier_to_text(state["dossier"])
    llm_contradictions: list[dict] = []
    try:
        prompt = render(load_prompt("revisor_continuidad", deps.prompts_dir), corte=chapter, contexto=context, guion=script)
        llm_contradictions = deps.llm.chat_json([{"role": "user", "content": prompt}],
                                                validator=_validate_contradictions, temperature=0.1)
    except Exception as e:  # noqa: BLE001 - un fallo del juez no debe bloquear la generación
        issues.append({"type": "revisor_llm", "severity": "info", "message": f"Revisión LLM no disponible: {str(e)[:120]}"})
    for c in llm_contradictions:
        if c["severidad"] in ("alta", "media"):
            issues.append({"type": "contradiccion", "severity": "error",
                           "message": f"Contradicción: «{c['cita']}» — {c['motivo']}"})

    # (b) Voz y estilo por LLM
    style: dict = {"items": {}, "sugerencias": []}
    try:
        prompt = render(load_prompt("revisor_estilo", deps.prompts_dir), voces=voices_to_text(state["dossier"], deps.voice_cards),
                        guion=script)
        style = deps.llm.chat_json([{"role": "user", "content": prompt}], validator=_validate_style, temperature=0.1)
    except Exception:  # noqa: BLE001
        pass
    failed = [k for k, v in style["items"].items() if not v]
    style_blocks = len(failed) >= cfg.get("style_fail_threshold", 2)

    errors = [i for i in issues if i["severity"] == "error"]
    approved = not errors and not style_blocks
    review = {
        "approved": approved,
        "issues": errors,
        "suggestions": style["sugerencias"] if style_blocks else [],
        "style_items": style["items"],
        "style_failed": failed,
        "code_warnings": [w["message"] for w in code["warnings"]],
        "code_errors": len(code["errors"]),
        "llm_contradictions": llm_contradictions,
    }
    history = list(state.get("history", []))
    history.append({"step": "revisor", "approved": approved, "errors": len(errors), "style_failed": failed,
                    "revision": state.get("script_revisions", 0)})
    return {"review": review, "script_revisions": state.get("script_revisions", 0) + (0 if approved else 1),
            "history": history}


def route_after_review(state: PipelineState, max_revisions: int) -> str:
    """Arista condicional: reescribe mientras haya problemas y queden vueltas."""
    review = state.get("review") or {}
    if review.get("approved"):
        return "fin"
    return "guionista" if state.get("script_revisions", 0) <= max_revisions else "fin"
