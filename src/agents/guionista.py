"""Agente 4 — Guionista (LLM): guion de manga en español.

``build_script_messages`` también lo usan los baselines S0/S1 para que la única diferencia
entre sistemas sea el contexto y los agentes, no el formato ni la guía de estilo.
"""
from __future__ import annotations

from .planificador import plan_to_text
from .state import (
    Deps,
    PipelineState,
    dossier_to_text,
    load_fewshot,
    load_prompt,
    render,
    voices_to_text,
)


def build_script_messages(deps: Deps, *, chapter: int, premise: str, context: str, plan_text: str = "",
                          voices: str = "", feedback: str = "") -> list[dict]:
    gen = deps.cfg.get("generation", {})
    system = render(
        load_prompt("guionista_system", deps.prompts_dir),
        guia_estilo=load_prompt("guia_estilo", deps.prompts_dir),
        formato=load_prompt("formato_guion", deps.prompts_dir),
        min_palabras=gen.get("min_words", 500), max_palabras=gen.get("max_words", 1000),
        fewshot=load_fewshot(deps.prompts_dir),
    )
    user = render(load_prompt("guionista_user", deps.prompts_dir), corte=chapter, premisa=premise,
                  contexto=context or "(sin contexto: usa solo tu conocimiento general y evita afirmar hechos dudosos)",
                  plan=plan_text, voces=voices, feedback=feedback)
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def format_script_feedback(state: PipelineState) -> str:
    """Correcciones del Revisor (y avisos del plan que no se pudieron resolver)."""
    lines: list[str] = []
    review = state.get("review") or {}
    for issue in review.get("issues", []):
        lines.append(f"- [{issue['type']}] {issue['message']}")
    for s in review.get("suggestions", []):
        lines.append(f"- [estilo] {s}")
    if not review:
        for issue in state.get("plan_issues", []):
            if issue["severity"] == "error":
                lines.append(f"- [plan] {issue['message']}")
    if not lines:
        return ""
    return "\n## CORRECCIONES QUE DEBES APLICAR (versión anterior)\n" + "\n".join(lines) + \
           ("\nPara cada corrección: localiza el fragmento citado y reescríbelo de forma que NO contradiga el "
            "canon (elimínalo si hace falta); no repitas el error en otra escena. Reescribe el guion completo, "
            "en español, conservando el resto de la historia.\n")


def run_guionista(state: PipelineState, deps: Deps) -> dict:
    dossier = state["dossier"]
    messages = build_script_messages(
        deps, chapter=state["chapter_cut"], premise=state["premise"], context=dossier_to_text(dossier),
        plan_text=plan_to_text(state["plan"]), voices=voices_to_text(dossier, deps.voice_cards),
        feedback=format_script_feedback(state),
    )
    resp = deps.llm_for("guionista").chat(messages)
    history = list(state.get("history", []))
    history.append({"step": "guionista", "words": len(resp.text.split()), "revision": state.get("script_revisions", 0)})
    return {"script": resp.text, "history": history}
