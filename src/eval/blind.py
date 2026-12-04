"""Textos anonimizados para la calibración humana del juez.

``export_blind`` copia las historias de varias ejecuciones a ``results/<out>/blind/T01.md``… sin sistema, configuración,
coste ni estado del Revisor, en orden aleatorio (con semilla), y deja ``blind_key.csv`` (T01 -> escenario, sistema, config)
que quien anota NO debe abrir hasta terminar. Por cada texto crea ``annotation/T01.csv``: una fila por afirmación que
hayan extraído los jueces (SIN su veredicto), filas libres para contradicciones omitidas y los 14 ítems binarios.
"""
from __future__ import annotations

import csv
import json
import random
from pathlib import Path

from .judge import ALL_ITEMS
from .report import load_scores

ITEM_TEXT = {
    "afiliaciones_correctas": "Nadie actúa como miembro de una organización a la que no pertenece según el canon.",
    "habilidades_coherentes": "Las habilidades mostradas coinciden con el canon (sin poderes inventados ni ajenos).",
    "personalidad_coherente": "La forma de actuar y hablar encaja con cada personaje.",
    "relaciones_correctas": "Las relaciones entre personajes (familia, rivalidad, lealtad) son las del canon.",
    "estado_vital_correcto": "Nadie aparece vivo en el presente si está muerto en el corte.",
    "sigue_la_premisa": "El guion desarrolla la premisa.",
    "espanol_correcto": "El español es correcto y natural.",
    "sin_repeticiones": "No hay repeticiones ni frases en bucle.",
    "formato_guion": "Respeta escenas, viñetas y diálogos.",
    "alivio_comico": "Hay alivio cómico.",
    "dialogos_breves": "Los diálogos son breves.",
    "onomatopeyas": "Usa onomatopeyas.",
    "voces_distintas": "Cada personaje suena distinto.",
    "gancho_final": "Cierra con un gancho.",
}
ANNOTATION_COLUMNS = ["tipo", "id", "texto", "cita", "humano", "gravedad", "comentario"]
N_OMITTED_ROWS = 3

README = """# Calibración humana del juez

Para cada texto `blind/T01.md`… abre `annotation/T01.csv` (Excel o similar, UTF-8) y rellena la columna `humano`:

- Filas `afirmacion`: busca la afirmación en la wiki y escribe **A** (apoyada), **C** (contradicha) o **SE** (sin evidencia
  tras buscar). Si es **C**, pon la `gravedad` (`alta` si cambia un hecho importante del canon, `baja` si es un detalle).
- Filas `omitida` (3 por texto): si el guion contradice el canon en algo que NO está en la lista, escribe en `texto` qué
  se contradice, en `cita` el fragmento del guion y la `gravedad`, y pon `C` en `humano`. Déjalas vacías si no hay más.
- Filas `item`: escribe **1** si se cumple la frase y **0** si no.

No abras `blind_key.csv` hasta haber terminado todos los textos (indica qué sistema generó cada uno).
Después: `python main.py agreement --annotations <esta carpeta>/annotation --runs <ejecuciones>`.
"""


def _norm(text: str) -> str:
    return " ".join(str(text).lower().split())


def collect_stories(results_dir: Path, runs: list[str], scenarios: list[str] | None = None,
                    systems: list[str] | None = None) -> dict[tuple[str, str, str], dict]:
    """Historias con guion de las ejecuciones dadas; si una (escenario, sistema, config) está repetida gana la última."""
    stories: dict[tuple[str, str, str], dict] = {}
    for run in runs:
        for f in sorted((Path(results_dir) / run).glob("gen_*.jsonl")):
            for line in f.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                if not (r.get("script") or "").strip() or (r.get("report") or {}).get("error"):
                    continue
                if (scenarios and r["scenario_id"] not in scenarios) or (systems and r["system"] not in systems):
                    continue
                stories[(r["scenario_id"], r["system"], r.get("config", ""))] = {**r, "run": run}
    return stories


def claims_by_story(results_dir: Path, runs: list[str]) -> dict[tuple[str, str, str], list[str]]:
    """Afirmaciones extraídas por TODOS los jueces para cada historia (unión sin repetidos, orden de aparición)."""
    out: dict[tuple[str, str, str], list[str]] = {}
    seen: dict[tuple[str, str, str], set[str]] = {}
    for row in load_scores(results_dir, runs):
        key = (row["scenario_id"], row["system"], row.get("config", ""))
        for v in row.get("verdicts") or []:
            n = _norm(v["claim"])
            if n not in seen.setdefault(key, set()):
                seen[key].add(n)
                out.setdefault(key, []).append(v["claim"].strip())
    return out


def _write_annotation(path: Path, claims: list[str]) -> None:
    rows = [{"tipo": "afirmacion", "id": f"C{i:02d}", "texto": c} for i, c in enumerate(claims, 1)]
    rows += [{"tipo": "omitida", "id": f"O{i}"} for i in range(1, N_OMITTED_ROWS + 1)]
    rows += [{"tipo": "item", "id": k, "texto": ITEM_TEXT[k]} for k in ALL_ITEMS]
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ANNOTATION_COLUMNS)
        w.writeheader()
        w.writerows(rows)


def has_annotations(out_dir: Path) -> bool:
    """¿Hay alguna anotación humana ya rellenada en ``out_dir/annotation``?"""
    for p in sorted((Path(out_dir) / "annotation").glob("T*.csv")):
        with open(p, encoding="utf-8-sig", newline="") as f:
            if any((row.get("humano") or "").strip() for row in csv.DictReader(f)):
                return True
    return False


def export_blind(results_dir: Path, scenarios: dict[str, dict], runs: list[str], out_name: str, seed: int = 42,
                 only_scenarios: list[str] | None = None, only_systems: list[str] | None = None,
                 force: bool = False) -> dict:
    """Devuelve ``{"out_dir", "n", "key"}``; ``key`` es la lista de filas de ``blind_key.csv``.

    Se niega a sobrescribir una carpeta con anotaciones ya rellenadas (``force=True`` para hacerlo igualmente).
    """
    if not force and has_annotations(Path(results_dir) / out_name):
        raise ValueError(f"results/{out_name} ya contiene anotaciones rellenadas: usa otro nombre (o --force)")
    stories = collect_stories(results_dir, runs, only_scenarios, only_systems)
    if not stories:
        raise ValueError("No hay historias con guion en las ejecuciones indicadas")
    claims = claims_by_story(results_dir, runs)
    keys = sorted(stories)
    random.Random(seed).shuffle(keys)
    out_dir = Path(results_dir) / out_name
    (out_dir / "blind").mkdir(parents=True, exist_ok=True)
    (out_dir / "annotation").mkdir(parents=True, exist_ok=True)
    key_rows = []
    for i, k in enumerate(keys, 1):
        tid = f"T{i:02d}"
        res, sc = stories[k], scenarios.get(k[0], {})
        header = [f"> **Corte:** capítulo {sc.get('capitulo_corte', '?')}"]
        if sc.get("premisa"):
            header.append(f"> **Premisa:** {sc['premisa']}")
        (out_dir / "blind" / f"{tid}.md").write_text(
            "\n".join(header) + "\n\n---\n\n" + res["script"].strip() + "\n", encoding="utf-8")
        _write_annotation(out_dir / "annotation" / f"{tid}.csv", claims.get(k, []))
        key_rows.append({"id": tid, "escenario": k[0], "sistema": k[1], "configuracion": k[2], "run": res["run"]})
    with open(out_dir / "blind_key.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "escenario", "sistema", "configuracion", "run"])
        w.writeheader()
        w.writerows(key_rows)
    (out_dir / "LEEME.md").write_text(README, encoding="utf-8")
    return {"out_dir": out_dir, "n": len(key_rows), "key": key_rows}
