"""Resúmenes cortos de capítulo (para el dossier del Archivista), sin LLM."""
from __future__ import annotations

import json
from pathlib import Path

from .cleaner import split_sections


def build_chapter_summaries(articles: list[dict], max_words: int = 160) -> dict[int, dict]:
    out: dict[int, dict] = {}
    for a in articles:
        if a["kind"] != "chapter" or not a["canon"] or not a["chapter"]:
            continue
        short = ""
        for sec in split_sections(a["text"]):
            if sec["heading"].lower() == "short summary":
                short = sec["body"]
                break
        if not short:
            for sec in split_sections(a["text"]):
                if sec["heading"].lower() == "long summary":
                    short = sec["body"]
                    break
        words = short.split()
        if len(words) > max_words:
            short = " ".join(words[:max_words]) + "…"
        out[a["chapter"]] = {"title": a.get("chapter_title") or "", "arc": a.get("arc") or "", "short": short}
    return out


def save_summaries(summaries: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in summaries.items()}, f, ensure_ascii=False)


def load_summaries(path: str | Path) -> dict[int, dict]:
    p = Path(path)
    if not p.exists():
        return {}
    with open(p, encoding="utf-8") as f:
        return {int(k): v for k, v in json.load(f).items()}
