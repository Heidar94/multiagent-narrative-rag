"""Prueba piloto de modelos: 5 premisas × N perfiles.

Mide: JSON válido (plan con la estructura que exige el Planificador), español, tokens/s y VRAM
(si hay ``nvidia-smi``). Carga el modelo en LM Studio con el contexto que vayas a usar (16K) ANTES de
lanzar cada perfil: la VRAM solo se puede leer desde fuera del servidor.
"""
from __future__ import annotations

import csv
import re
import subprocess
import time
from pathlib import Path

from ..agents.planificador import validate_plan
from ..config import llm_profile
from .client import LLMClient, LLMError

PREMISES = [
    "Luffy y Zoro se pierden en un pueblo costero y acaban ayudando a un panadero con un problema inesperado.",
    "Nami descubre que falta dinero en el barco y sospecha de todos, menos de quien debería.",
    "Usopp cuenta una historia exagerada a unos niños, pero la realidad la supera.",
    "Sanji prepara una cena especial mientras el resto de la tripulación intenta distraerlo.",
    "Una tormenta obliga a la tripulación a refugiarse en una isla desconocida.",
]
_PROMPT = (
    "Diseña la estructura de un capítulo corto de manga de One Piece para esta premisa. Responde SOLO con JSON con "
    'esta forma: {{"titulo": "...", "beats": [{{"id": 1, "resumen": "...", "ubicacion": "...", '
    '"linea_temporal": "presente", "personajes": ["..."], "afirmaciones": [], "vinetas": ["..."]}}]}} '
    "con 3 a 5 beats, en español.\n\nPREMISA: {premisa}"
)
_ES = {"el", "la", "los", "las", "de", "que", "y", "en", "un", "una", "con", "por", "para", "se", "su", "del", "al"}
_EN = {"the", "and", "of", "to", "in", "is", "that", "with", "for", "his", "her", "they", "are", "this"}


def spanish_ratio(text: str) -> float:
    words = re.findall(r"[a-záéíóúñü]+", text.lower())
    es, en = sum(w in _ES for w in words), sum(w in _EN for w in words)
    return es / (es + en) if es + en else 0.0


def vram_used_mb() -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10)
        return int(out.stdout.strip().splitlines()[0]) if out.returncode == 0 else None
    except (OSError, ValueError, subprocess.TimeoutExpired, IndexError):
        return None


def run_pilot(cfg: dict, profiles: list[str], out_csv: str | Path) -> list[dict]:
    rows: list[dict] = []
    for name in profiles:
        client = LLMClient(llm_profile(cfg, name))
        print(f"\n== Perfil {name} ({client.model}) ==")
        for i, premise in enumerate(PREMISES, start=1):
            t0 = time.time()
            row = {"profile": name, "model": client.model, "premise": i, "json_ok": False, "es_ratio": 0.0,
                   "tokens_s": 0.0, "completion_tokens": 0, "seconds": 0.0, "vram_mb": None, "error": ""}
            try:
                resp = client.chat([{"role": "user", "content": _PROMPT.format(premisa=premise)}],
                                   temperature=0.4, max_tokens=2500)
                row["completion_tokens"] = resp.completion_tokens
                row["seconds"] = round(resp.seconds, 2)
                row["tokens_s"] = round(resp.completion_tokens / resp.seconds, 1) if resp.seconds else 0.0
                row["es_ratio"] = round(spanish_ratio(resp.text), 2)
                try:
                    from .client import extract_json

                    validate_plan(extract_json(resp.text))
                    row["json_ok"] = True
                except ValueError as e:
                    row["error"] = f"json: {e}"[:120]
            except LLMError as e:
                row["error"] = str(e)[:120]
            row["vram_mb"] = vram_used_mb()
            rows.append(row)
            print(f"  premisa {i}: json={row['json_ok']} es={row['es_ratio']} tok/s={row['tokens_s']} "
                  f"vram={row['vram_mb']} {row['error']}")
    out = Path(out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nResultados en {out}")
    return rows
