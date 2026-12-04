"""Juez automático: tasa de afirmaciones contradictorias (estilo FActScore) y checklists
binarios (estilo CheckEval) + violaciones temporales por grafo.

El juez usa un perfil de LLM DISTINTO al generador (``llm.judge``) y se ejecuta también de
forma cruzada. La validez se comprueba con anotación humana (``stats.cohen_kappa``).
"""
from __future__ import annotations

from typing import Any

from ..agents.script_format import word_count
from ..agents.state import Deps, dossier_to_text, load_prompt, render, voices_to_text
from ..retrieval.search import format_hits
from .kg_checks import check_script

CONSISTENCY_ITEMS = ["afiliaciones_correctas", "habilidades_coherentes", "personalidad_coherente",
                     "relaciones_correctas", "estado_vital_correcto"]
QUALITY_ITEMS = ["sigue_la_premisa", "espanol_correcto", "sin_repeticiones", "formato_guion"]
STYLE_ITEMS = ["alivio_comico", "dialogos_breves", "onomatopeyas", "voces_distintas", "gancho_final"]
ALL_ITEMS = CONSISTENCY_ITEMS + QUALITY_ITEMS + STYLE_ITEMS
VERDICTS = ("APOYADA", "CONTRADICHA", "SIN_EVIDENCIA")


def _validate_claims(obj: Any) -> list[str]:
    if not isinstance(obj, dict) or not isinstance(obj.get("afirmaciones"), list):
        raise ValueError("falta la lista 'afirmaciones'")
    return [str(c).strip() for c in obj["afirmaciones"] if str(c).strip()]


def _validate_verdict(obj: Any) -> dict:
    if not isinstance(obj, dict) or str(obj.get("veredicto", "")).upper() not in VERDICTS:
        raise ValueError(f"'veredicto' debe ser uno de {VERDICTS}")
    return {"veredicto": str(obj["veredicto"]).upper(), "razon": str(obj.get("razon", ""))[:300]}


def _validate_items(obj: Any) -> dict[str, bool]:
    if not isinstance(obj, dict):
        raise ValueError("se esperaba un objeto JSON plano")
    return {k: bool(obj.get(k, False)) for k in ALL_ITEMS}


class Judge:
    def __init__(self, deps: Deps, name: str = "judge"):
        self.deps, self.llm, self.name = deps, deps.llm, name

    def extract_claims(self, script: str) -> list[str]:
        cfg = self.deps.cfg.get("eval", {})
        prompt = render(load_prompt("judge_claims", self.deps.prompts_dir), max=cfg.get("max_claims", 15), guion=script)
        return self.llm.chat_json([{"role": "user", "content": prompt}], validator=_validate_claims,
                                  temperature=0.0)[: cfg.get("max_claims", 15)]

    def evidence_for(self, claim: str, chapter: int) -> str:
        k = self.deps.cfg.get("eval", {}).get("evidence_k", 4)
        parts = []
        facts = []
        for _, node in self.deps.kg.find_mentions(claim)[:3]:
            f = self.deps.kg.lookup(node, chapter)
            if f:
                from ..agents.state import entity_line

                facts.append(entity_line(f))
        if facts:
            parts.append("Grafo:\n" + "\n".join(facts))
        parts.append(format_hits(self.deps.retriever.search(claim, chapter, k=k), max_chars=3500))
        return "\n\n".join(parts)

    def verify(self, claim: str, chapter: int) -> dict:
        prompt = render(load_prompt("judge_verify", self.deps.prompts_dir), corte=chapter, afirmacion=claim,
                        evidencia=self.evidence_for(claim, chapter))
        try:
            v = self.llm.chat_json([{"role": "user", "content": prompt}], validator=_validate_verdict, temperature=0.0)
        except Exception:  # noqa: BLE001
            v = {"veredicto": "SIN_EVIDENCIA", "razon": "fallo del juez"}
        return {"claim": claim, **v}

    def checklist(self, script: str, scenario: dict, dossier: dict | None = None) -> dict[str, bool]:
        chapter = int(scenario["capitulo_corte"])
        if dossier is None:
            from ..agents.archivista import run_archivista

            dossier = run_archivista({"chapter_cut": chapter, "premise": scenario["premisa"],
                                      "character_hints": scenario.get("personajes", [])}, self.deps)["dossier"]
        prompt = render(load_prompt("judge_checklist", self.deps.prompts_dir), corte=chapter, premisa=scenario["premisa"],
                        contexto=dossier_to_text(dossier), voces=voices_to_text(dossier, self.deps.voice_cards),
                        guion=script)
        try:
            return self.llm.chat_json([{"role": "user", "content": prompt}], validator=_validate_items, temperature=0.0)
        except Exception:  # noqa: BLE001
            return {}

    def score(self, result: dict, scenario: dict, config: str = "") -> dict:
        script, chapter = result["script"], int(scenario["capitulo_corte"])
        kg_res = check_script(script, self.deps.kg, chapter)
        try:
            claims = self.extract_claims(script)
        except Exception:  # noqa: BLE001
            claims = []
        verdicts = [self.verify(c, chapter) for c in claims]
        n_contra = sum(v["veredicto"] == "CONTRADICHA" for v in verdicts)
        n_unsup = sum(v["veredicto"] == "SIN_EVIDENCIA" for v in verdicts)
        items = self.checklist(script, scenario)

        def mean(keys: list[str]) -> float | None:
            vals = [items[k] for k in keys if k in items]
            return round(sum(vals) / len(vals), 4) if vals else None

        return {
            "scenario_id": result["scenario_id"], "system": result["system"], "config": config, "judge": self.name,
            "n_claims": len(claims), "n_contradicted": n_contra,
            "n_supported": len(claims) - n_contra - n_unsup, "n_unsupported": n_unsup,
            "contradiction_rate": round(n_contra / len(claims), 4) if claims else None,
            # cota pesimista: toda afirmación SIN_EVIDENCIA se cuenta como contradicha
            "contradiction_rate_upper": round((n_contra + n_unsup) / len(claims), 4) if claims else None,
            "temporal_violations": len(kg_res["errors"]), "temporal_warnings": len(kg_res["warnings"]),
            "consistency_score": mean(CONSISTENCY_ITEMS), "quality_score": mean(QUALITY_ITEMS),
            "style_score": mean(STYLE_ITEMS), "items": items, "verdicts": verdicts,
            "kg_errors": [e["message"] for e in kg_res["errors"]],
            "words": word_count(script),
            "tokens": result["metrics"].get("prompt_tokens", 0) + result["metrics"].get("completion_tokens", 0),
            "seconds": result["metrics"].get("wall_seconds", 0),
        }
