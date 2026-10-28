"""S0 — LLM solo: el modelo recibe la premisa y el capítulo de corte, sin recuperación ni agentes."""
from __future__ import annotations

import time

from ..agents.guionista import build_script_messages
from ..agents.state import Deps


def run_llm_only(deps: Deps, scenario: dict) -> dict:
    before = deps.llm.stats.snapshot()
    t0 = time.time()
    messages = build_script_messages(deps, chapter=int(scenario["capitulo_corte"]), premise=scenario["premisa"],
                                     context="")
    resp = deps.llm.chat(messages)
    return {
        "scenario_id": scenario["id"], "system": "S0", "script": resp.text, "plan": None,
        "report": {"entities": [], "history": []},
        "metrics": {**deps.llm.stats.delta(before), "wall_seconds": round(time.time() - t0, 2)},
    }
