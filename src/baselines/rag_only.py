"""S1 — RAG simple: top-k de fragmentos (capítulo <= N) como contexto, sin grafo ni agentes."""
from __future__ import annotations

import time

from ..agents.guionista import build_script_messages
from ..agents.state import Deps
from ..retrieval.search import format_hits


def run_rag_only(deps: Deps, scenario: dict) -> dict:
    before = deps.llm.stats.snapshot()
    t0 = time.time()
    chapter = int(scenario["capitulo_corte"])
    k = deps.agent_cfg.get("retrieval_k", 8)
    hits = deps.retriever.search(scenario["premisa"], chapter, k=k)
    context = "### Fragmentos del canon relevantes\n" + format_hits(hits)
    messages = build_script_messages(deps, chapter=chapter, premise=scenario["premisa"], context=context)
    resp = deps.llm.chat(messages)
    return {
        "scenario_id": scenario["id"], "system": "S1", "script": resp.text, "plan": None,
        "report": {"entities": [], "history": [], "retrieved": [h.id for h in hits]},
        "metrics": {**deps.llm.stats.delta(before), "wall_seconds": round(time.time() - t0, 2)},
    }
