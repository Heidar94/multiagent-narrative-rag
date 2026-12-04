"""Estado compartido del pipeline y dependencias inyectadas en los agentes."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypedDict

from ..config import ROOT


AGENT_ROLES = ("archivista", "planificador", "guionista", "revisor")


class PipelineState(TypedDict, total=False):
    # entrada
    scenario: dict
    premise: str
    chapter_cut: int
    character_hints: list[str]
    # Archivista
    dossier: dict
    # Planificador / Verificador del plan
    plan: dict
    plan_issues: list[dict]
    plan_revisions: int
    # Guionista / Revisor
    script: str
    review: dict
    script_revisions: int
    best_script: str
    best_score: list
    # trazabilidad
    history: list[dict]


@dataclass
class Deps:
    """Todo lo que los agentes necesitan (se inyecta por cierre en los nodos)."""

    llm: Any
    kg: Any
    retriever: Any
    cfg: dict
    voice_cards: dict = field(default_factory=dict)
    summaries: dict = field(default_factory=dict)  # {capítulo: {"title","arc","short"}}
    prompts_dir: Path = ROOT / "prompts"
    role_llms: dict = field(default_factory=dict)  # {"guionista": cliente, ...}: modelo propio de un agente

    @property
    def agent_cfg(self) -> dict:
        return self.cfg.get("agents", {})

    def llm_for(self, role: str):
        """Cliente LLM del agente ``role``; si no tiene modelo propio, el general (``llm``)."""
        return self.role_llms.get(role, self.llm)

    def _clients(self) -> list:
        seen: dict[int, Any] = {}
        for c in (self.llm, *self.role_llms.values()):
            seen[id(c)] = c
        return list(seen.values())

    def usage_snapshot(self) -> dict:
        """Uso acumulado (llamadas, tokens, segundos) sumando todos los modelos en juego."""
        total = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "seconds": 0.0}
        for c in self._clients():
            for k, v in c.stats.snapshot().items():
                total[k] += v
        total["seconds"] = round(total["seconds"], 2)
        return total

    def usage_delta(self, before: dict) -> dict:
        now = self.usage_snapshot()
        return {k: round(now[k] - before[k], 2) if k == "seconds" else now[k] - before[k] for k in now}


# --------------------------------------------------------------------------- prompts
_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)


def load_prompt(name: str, prompts_dir: Path = ROOT / "prompts") -> str:
    text = (Path(prompts_dir) / f"{name}.md").read_text(encoding="utf-8")
    return _COMMENT_RE.sub("", text).strip()


def render(template: str, **values: Any) -> str:
    """Sustituye ``{{clave}}``. Las llaves de los ejemplos JSON del prompt no se tocan."""
    for k, v in values.items():
        template = template.replace("{{" + k + "}}", str(v))
    return template


def load_fewshot(prompts_dir: Path = ROOT / "prompts") -> str:
    d = Path(prompts_dir) / "fewshot"
    parts = [p.read_text(encoding="utf-8").strip() for p in sorted(d.glob("*.md")) if p.name.lower() != "readme.md"]
    if not parts:
        return ""
    return "## Ejemplos de escenas (imita el formato y el tono, no el contenido)\n\n" + "\n\n---\n\n".join(parts)


# --------------------------------------------------------------------------- dossier
def entity_line(e: dict) -> str:
    if e.get("type") != "character":
        return f"- {e['name']} ({e.get('type', 'entidad')})"
    parts = [f"estado en el corte={e['status_at_cut']}"]
    if e.get("debut_chapter") is not None:
        parts.append(f"debut cap. {e['debut_chapter']}")
    if e.get("death_chapter") is not None:
        parts.append(f"muere cap. {e['death_chapter']}")
    if e.get("affiliations"):
        parts.append("afiliación actual: " + ", ".join(e["affiliations"][:5]))
    if e.get("former_affiliations"):
        parts.append("antiguas: " + ", ".join(e["former_affiliations"][:4]))
    if e.get("epithet"):
        parts.append(f"apodo: {e['epithet']}")
    return f"- {e['name']}: " + "; ".join(parts)


def dossier_to_text(dossier: dict, max_evidence_chars: int = 6000) -> str:
    out: list[str] = []
    if dossier.get("entities"):
        out.append("### Estado de los personajes en el capítulo de corte")
        out += [entity_line(e) for e in dossier["entities"]]
    dead = [e["name"] for e in dossier.get("entities", [])
            if e.get("type") == "character" and e.get("status_at_cut") == "dead"]
    if dead:
        out.append("\n### HECHOS INMUTABLES (canon, no se pueden cambiar)")
        for name in dead:
            out.append(f"- {name} ha muerto. Su muerte es irreversible: nadie pudo ni puede salvarlo, "
                       "y solo puede aparecer en recuerdos o flashbacks.")
            facts = (dossier.get("death_facts") or {}).get(name) or []
            for f in facts:
                est = " (capítulo estimado)" if f.get("estimated") and f is facts[0] else ""
                # sin el título del capítulo: el modelo lo copiaba como texto dentro de una viñeta
                out.append(f"  - Resumen oficial, cap. {f['chapter']}{est}: {f['short']}")
            if facts:
                out.append("  Si muestras esta muerte, que coincida con ese resumen (quién, dónde y cómo); "
                           "no inventes otra causa ni otros responsables.")
    if dossier.get("relations"):
        out.append("\n### Historia compartida entre los personajes (apariciones conjuntas en el canon hasta el corte)")
        for r in dossier["relations"]:
            trato = "ya se conocen" if r["count"] >= 3 else "han coincidido"
            line = (f"- {r['a']} y {r['b']}: {trato} (primera vez en el cap. {r['first']}, "
                    f"última en el cap. {r['last']}; {r['count']} capítulos juntos).")
            if r.get("first_short"):
                line += f" Resumen de ese capítulo: {r['first_short'][:220]}"
            out.append(line)
        out.append("No los presentes como desconocidos ni contradigas lo que ya compartieron.")
    if dossier.get("recent_chapters"):
        out.append("\n### Últimos capítulos (resumen)")
        for c in dossier["recent_chapters"]:
            out.append(f"- Cap. {c['chapter']} — {c.get('title', '')} ({c.get('arc', '')}): {c['short']}")
    if dossier.get("evidence"):
        out.append("\n### Fragmentos del canon relevantes")
        used = 0
        for ev in dossier["evidence"]:
            if used + len(ev) > max_evidence_chars:
                break
            out.append(ev)
            used += len(ev)
    return "\n".join(out)


def voices_to_text(dossier: dict, voice_cards: dict, max_chars_each: int = 500) -> str:
    lines = []
    for e in dossier.get("entities", []):
        card = voice_cards.get(e["name"])
        if not card or e.get("type") != "character" or e.get("status_at_cut") in ("not_debuted",):
            continue
        cues = " ".join(card.get("speech_cues", []))[:max_chars_each] or card.get("personality", "")[:max_chars_each]
        lines.append(f"- **{e['name']}**: {cues}")
    return "## FICHAS DE VOZ\n" + "\n".join(lines) if lines else ""
