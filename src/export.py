"""Exporta las historias generadas (``gen_*.jsonl``) a Markdown legible, un archivo por historia."""
from __future__ import annotations

import json
import re
from pathlib import Path

from .agents.script_format import word_count

SYSTEM_NAMES = {"S0": "LLM solo", "S1": "RAG simple", "S2": "multi-agente"}


def _slug(text: str) -> str:
    return re.sub(r"[^\w+.-]+", "_", text, flags=re.UNICODE).strip("_")


def md_path(out_dir: Path, res: dict) -> Path:
    """``<out_dir>/md/<escenario>__<sistema>__<configuración>.md``."""
    name = f"{res['scenario_id']}__{res['system']}__{_slug(res.get('config', 'config'))}.md"
    return Path(out_dir) / "md" / name


def story_to_markdown(res: dict, scenario: dict | None = None) -> str:
    """Cabecera con los datos de la ejecución + el guion tal cual (que ya viene en Markdown)."""
    m = res.get("metrics") or {}
    rep = res.get("report") or {}
    sc = scenario or {}
    system = res["system"]
    lines = [f"> **Escenario:** {res['scenario_id']}"
             + (f" · arco {sc['arco']}" if sc.get("arco") else "")
             + (f" · corte: capítulo {sc['capitulo_corte']}" if sc.get("capitulo_corte") else ""),
             f"> **Sistema:** {system} ({SYSTEM_NAMES.get(system, '')}) · **Configuración:** {res.get('config', '?')}"]
    if sc.get("premisa"):
        lines.append(f"> **Premisa:** {sc['premisa']}")
    stats = []
    if res.get("script"):
        stats.append(f"{word_count(res['script'])} palabras")
    if m.get("wall_seconds") is not None:
        stats.append(f"{m['wall_seconds']} s")
    if m.get("calls"):
        stats.append(f"{m['calls']} llamadas, {m.get('prompt_tokens', 0) + m.get('completion_tokens', 0)} tokens")
    if stats:
        lines.append("> **Coste:** " + " · ".join(stats))
    review = rep.get("review") or {}
    if system == "S2" and review:
        lines.append(f"> **Revisor:** {'aprobado' if review.get('approved') else 'NO aprobado'} · "
                     f"{rep.get('script_revisions', 0)} reescrituras del guion · "
                     f"{rep.get('plan_revisions', 0)} del plan")
    if rep.get("error"):
        lines.append(f"> **ERROR en la generación:** {rep['error']}")
    body = (res.get("script") or "").strip() or "_(sin guion)_"
    return "\n".join(lines) + "\n\n---\n\n" + body + "\n"


def export_story(res: dict, out_dir: Path, scenario: dict | None = None) -> Path:
    path = md_path(out_dir, res)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(story_to_markdown(res, scenario), encoding="utf-8")
    return path


def export_file(gen_file: Path, scenarios: dict[str, dict] | None = None) -> list[Path]:
    """Exporta todas las historias de un ``gen_*.jsonl`` (junto a él, en ``md/``)."""
    gen_file = Path(gen_file)
    scenarios = scenarios or {}
    out = []
    with open(gen_file, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                res = json.loads(line)
                out.append(export_story(res, gen_file.parent, scenarios.get(res["scenario_id"])))
    return out
