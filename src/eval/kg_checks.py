"""Comprobaciones automáticas de un guion contra el grafo (métrica "violaciones temporales").

Un guion se parte en escenas (``[PRESENTE]`` / ``[FLASHBACK]``). Con el grafo se detecta:
  * ``dead_speaker`` / ``dead_participant``: personaje muerto en N que habla o aparece en una escena PRESENTE.
  * ``not_debuted``: personaje que aún no ha debutado en N y participa (habla) en una escena PRESENTE.
  * ``unknown_speaker`` (aviso): emisor que no existe en el grafo (¿personaje inventado?).
  * ``dead_mention`` / ``not_debuted_mention`` (avisos): nombres en descripciones/diálogos.
Solo los ``errors`` cuentan como violación; los avisos se reportan aparte.
"""
from __future__ import annotations

import re

from ..agents.script_format import parse_script
from ..kg.queries import KnowledgeGraph

_ROLE_WORDS = re.compile(r"^(?:voz|todos|gritos|multitud|pueblo|soldado|soldados|marine|marines|piratas|"
                         r"anciano|niño|niña|aldeano|aldeanos|ambos|varios|coro|crew|tripulación)\b", re.IGNORECASE)


def check_script(script: str, kg: KnowledgeGraph, chapter: int) -> dict:
    """Devuelve ``{"errors": [...], "warnings": [...], "n_scenes": int}``."""
    scenes = parse_script(script)
    errors: list[dict] = []
    warnings: list[dict] = []
    for sc in scenes:
        # Participantes: quienes hablan + nombres citados en la escena
        speakers = {kg.resolve(s) or s: s for s in sc.speakers if not _ROLE_WORDS.match(s)}
        mentioned = {node for _, node in kg.find_mentions(sc.body)}
        for display, raw in speakers.items():
            status = kg.status_at(display, chapter)
            if status == "unknown_entity":
                warnings.append({"type": "unknown_speaker", "scene": sc.number, "entity": raw,
                                 "message": f"Escena {sc.number}: '{raw}' habla pero no existe en el grafo."})
            elif not sc.flashback and status in ("dead", "not_debuted"):
                kind = "dead_speaker" if status == "dead" else "not_debuted"
                errors.append({"type": kind, "scene": sc.number, "entity": display, "severity": "error",
                               "message": f"Escena {sc.number} [PRESENTE]: {display} " +
                                          ("está muerto" if status == "dead" else "aún no ha debutado") +
                                          f" en el capítulo {chapter}."})
        for node in mentioned - set(speakers):
            status = kg.status_at(node, chapter)
            if sc.flashback:
                continue
            if status == "dead":
                warnings.append({"type": "dead_mention", "scene": sc.number, "entity": node,
                                 "message": f"Escena {sc.number}: se nombra a {node} (muerto en N); "
                                            "comprueba que sea solo un recuerdo."})
            elif status == "not_debuted":
                warnings.append({"type": "not_debuted_mention", "scene": sc.number, "entity": node,
                                 "message": f"Escena {sc.number}: se nombra a {node}, que aún no ha debutado en N."})
    return {"errors": errors, "warnings": warnings, "n_scenes": len(scenes)}
