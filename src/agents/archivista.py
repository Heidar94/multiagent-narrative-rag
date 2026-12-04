"""Agente 1 — Archivista (LLM + herramientas).

Enlaza las entidades de la premisa (alias = redirecciones de la wiki), deja que el LLM
amplíe la búsqueda con ``kg_lookup`` y ``vector_search`` y construye el *dossier* con:
estado exacto de cada personaje en N (grafo), resúmenes de los últimos capítulos y
fragmentos del canon (vector, ``capítulo <= N``).
"""
from __future__ import annotations

import json

from ..retrieval.search import format_hit
from .facts import attach_kg_facts
from .state import Deps, PipelineState, load_prompt, render

TOOLS = [
    {"type": "function", "function": {
        "name": "kg_lookup",
        "description": "Estado exacto de un personaje en el capítulo de corte (vivo/muerto, debut, afiliaciones).",
        "parameters": {"type": "object", "properties": {"entidad": {"type": "string"}}, "required": ["entidad"]}}},
    {"type": "function", "function": {
        "name": "vector_search",
        "description": "Busca fragmentos de resúmenes de capítulos (solo hasta el capítulo de corte).",
        "parameters": {"type": "object", "properties": {"consulta": {"type": "string"}}, "required": ["consulta"]}}},
]


class _Toolbox:
    """Ejecuta las herramientas y recuerda qué entidades y fragmentos se han tocado."""

    def __init__(self, deps: Deps, chapter: int):
        self.deps, self.chapter = deps, chapter
        self.entities: dict[str, dict] = {}
        self.hits: dict[str, str] = {}

    def add_entity(self, name: str) -> dict | None:
        fact = self.deps.kg.lookup(name, self.chapter)
        if fact and fact["name"] not in self.entities:
            self.entities[fact["name"]] = fact
        return fact

    def search(self, query: str, k: int | None = None) -> list:
        k = k or self.deps.agent_cfg.get("retrieval_k", 8)
        hits = self.deps.retriever.search(query, self.chapter, k=k)
        for h in hits:
            self.hits.setdefault(h.id, format_hit(h))
        return hits

    def call(self, name: str, args: dict) -> str:
        if name == "kg_lookup":
            fact = self.add_entity(str(args.get("entidad", "")))
            return json.dumps(fact if fact else {"error": "entidad no encontrada en el grafo"}, ensure_ascii=False)
        if name == "vector_search":
            hits = self.search(str(args.get("consulta", "")), k=4)
            return "\n\n".join(format_hit(h)[:700] for h in hits) or "sin resultados"
        return json.dumps({"error": f"herramienta desconocida: {name}"})


def _recent_chapters(deps: Deps, chapter: int, n: int) -> list[dict]:
    out = []
    for num in range(chapter, max(chapter - n, 0), -1):
        s = deps.summaries.get(num) or deps.summaries.get(str(num))
        if s and s.get("short"):
            out.append({"chapter": num, "title": s.get("title", ""), "arc": s.get("arc", ""), "short": s["short"]})
    return sorted(out, key=lambda c: c["chapter"])


def run_archivista(state: PipelineState, deps: Deps) -> dict:
    chapter = state["chapter_cut"]
    premise = state["premise"]
    cfg = deps.agent_cfg
    box = _Toolbox(deps, chapter)

    # 1. Enlace determinista de entidades (premisa + pistas del escenario)
    for hint in state.get("character_hints", []):
        box.add_entity(hint)
    for _, node in deps.kg.find_mentions(premise):
        box.add_entity(node)
    linked = list(box.entities)

    # 2. Bucle de herramientas con el LLM (si el servidor/modelo no soporta tools, se sigue sin él)
    tool_trace: list[dict] = []
    messages = [{"role": "system", "content": render(load_prompt("archivista", deps.prompts_dir), corte=chapter,
                                                     premisa=premise, entidades=", ".join(linked) or "ninguna")},
                {"role": "user", "content": "Reúne el contexto canónico necesario para esta premisa."}]
    try:
        for _ in range(cfg.get("archivist_tool_steps", 3)):
            resp = deps.llm_for("archivista").chat(messages, tools=TOOLS, temperature=0.2, max_tokens=800)
            if not resp.tool_calls:
                break
            messages.append(resp.raw_message or {"role": "assistant", "content": resp.text, "tool_calls": resp.tool_calls})
            for tc in resp.tool_calls:
                fn = tc.get("function", {})
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                result = box.call(fn.get("name", ""), args)
                tool_trace.append({"tool": fn.get("name"), "args": args})
                messages.append({"role": "tool", "tool_call_id": tc.get("id", ""), "content": result[:3000]})
    except Exception as e:  # noqa: BLE001 - el Archivista nunca debe tumbar el pipeline
        tool_trace.append({"error": str(e)[:200]})

    # 3. Recuperación base (siempre): la premisa como consulta + una por personaje principal
    box.search(premise, k=cfg.get("retrieval_k", 8))
    for name in list(box.entities)[:3]:
        box.search(f"{name} {premise[:120]}", k=3)

    entities = list(box.entities.values())[: cfg.get("max_entities", 8)]
    dossier = {
        "entities": entities,
        "recent_chapters": _recent_chapters(deps, chapter, cfg.get("recent_chapters", 3)),
        "evidence": list(box.hits.values()),
        "tool_trace": tool_trace,
    }
    attach_kg_facts(dossier, deps.kg, deps.summaries, chapter, cfg)
    return {"dossier": dossier}
