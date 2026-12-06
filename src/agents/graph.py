"""Orquestación determinista del pipeline S2 con LangGraph.

    START -> archivista -> planificador -> verificador_plan --(errores y quedan vueltas)--> planificador
                                                  \\--> guionista -> revisor --(rechazo y quedan vueltas)--> guionista
                                                                          \\--> END

Si ``langgraph`` no está instalado se usa un ejecutor propio con exactamente las mismas funciones
de nodo y de enrutado (``SimplePipeline``), de modo que el comportamiento es idéntico.
"""
from __future__ import annotations

import time
from functools import partial

from .archivista import run_archivista
from .guionista import run_guionista
from .planificador import route_after_plan_check, run_planificador, run_verificador_plan
from .revisor import route_after_review, run_revisor
from .state import Deps, PipelineState, dossier_to_text


class SimplePipeline:
    """Mismo grafo, ejecutado con un bucle Python (fallback sin langgraph)."""

    def __init__(self, nodes: dict, route_plan, route_review):
        self.nodes, self.route_plan, self.route_review = nodes, route_plan, route_review

    def invoke(self, state: PipelineState) -> PipelineState:
        state = dict(state)

        def step(name: str) -> None:
            state.update(self.nodes[name](state))

        step("archivista")
        step("planificador")
        while True:
            step("verificador_plan")
            if self.route_plan(state) == "planificador":
                step("planificador")
                continue
            break
        while True:
            step("guionista")
            step("revisor")
            if self.route_review(state) == "guionista":
                continue
            break
        return state  # type: ignore[return-value]


def build_pipeline(deps: Deps, use_langgraph: bool | None = None):
    cfg = deps.agent_cfg
    max_plan = cfg.get("max_plan_revisions", 1)
    max_script = cfg.get("max_script_revisions", 2)
    nodes = {
        "archivista": partial(run_archivista, deps=deps),
        "planificador": partial(run_planificador, deps=deps),
        "verificador_plan": partial(run_verificador_plan, deps=deps),
        "guionista": partial(run_guionista, deps=deps),
        "revisor": partial(run_revisor, deps=deps),
    }
    route_plan = partial(route_after_plan_check, max_revisions=max_plan)
    route_review = partial(route_after_review, max_revisions=max_script)

    if use_langgraph is None:
        use_langgraph = cfg.get("use_langgraph", True)
    if use_langgraph:
        try:
            from langgraph.graph import END, START, StateGraph

            g = StateGraph(PipelineState)
            for name, fn in nodes.items():
                g.add_node(name, fn)
            g.add_edge(START, "archivista")
            g.add_edge("archivista", "planificador")
            g.add_edge("planificador", "verificador_plan")
            g.add_conditional_edges("verificador_plan", route_plan,
                                    {"planificador": "planificador", "guionista": "guionista"})
            g.add_edge("guionista", "revisor")
            g.add_conditional_edges("revisor", route_review, {"guionista": "guionista", "fin": END})
            return g.compile()
        except ImportError:
            pass
    return SimplePipeline(nodes, route_plan, route_review)


def run_scenario(deps: Deps, scenario: dict, pipeline=None) -> dict:
    """Ejecuta S2 sobre un escenario y devuelve el resultado serializable (guion + informe)."""
    pipeline = pipeline or build_pipeline(deps)
    before = deps.usage_snapshot()
    t0 = time.time()
    state = pipeline.invoke({
        "scenario": scenario, "premise": scenario["premisa"], "chapter_cut": int(scenario["capitulo_corte"]),
        "character_hints": scenario.get("personajes", []), "plan_revisions": 0, "script_revisions": 0, "history": [],
    })
    usage = deps.usage_delta(before)
    return {
        "scenario_id": scenario["id"],
        "system": "S2",
        "script": state.get("best_script") or state.get("script", ""),
        "plan": state.get("plan"),
        "report": {
            "history": state.get("history", []),
            "plan_issues": state.get("plan_issues", []),
            "review": state.get("review", {}),
            "plan_revisions": state.get("plan_revisions", 0),
            "script_revisions": state.get("script_revisions", 0),
            "best_score": state.get("best_score"),
            "entities": [e["name"] for e in state.get("dossier", {}).get("entities", [])],
            "tool_trace": state.get("dossier", {}).get("tool_trace", []),
            # lo que vieron el Planificador, el Guionista y el Revisor (datos y texto tal cual se les pasó)
            "dossier": state.get("dossier"),
            "dossier_text": dossier_to_text(state.get("dossier") or {}),
        },
        "metrics": {**usage, "wall_seconds": round(time.time() - t0, 2)},
    }
