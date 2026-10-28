"""Fichas de voz por personaje, extraídas del corpus SIN LLM.

Una ficha reúne: texto de la sección *Personality* (ficha o subpágina ``/Personality``),
frases con pistas de habla (risa, muletillas, "says", "speaks"...) y los *Running Gags*.
Es un borrador automático: Jorge debe revisar a mano las fichas de los personajes
de los escenarios de evaluación (decisión 3 de CLAUDE.md).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .cleaner import split_sections

_SPEECH_HINT = re.compile(
    r"\b(laugh\w*|catchphrase\w*|verbal tic|says?|said|speaks?|speech|tends to (?:say|end)|"
    r"ends? (?:his|her|their) sentences|accent|dialect|shout\w*|exclaim\w*|cries|yells?)\b",
    re.IGNORECASE,
)
_SECTION_KEYS = ("personality", "running gag", "laughter", "speech", "catchphrase")


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.replace("\n", " ")) if s.strip()]


def build_voice_card(rec: dict, personality_subpage: dict | None = None,
                     max_personality_chars: int = 1500, max_speech: int = 6) -> dict | None:
    texts: list[str] = []
    gags: list[str] = []
    sections = split_sections(rec["text"])
    for sec in sections:
        heading = sec["heading"].lower()
        if "personality" in heading and sec["body"]:
            texts.append(sec["body"])
        elif ("running gag" in heading or "catchphrase" in heading or "laughter" in heading) and sec["body"]:
            gags.append(sec["body"])
    if personality_subpage and personality_subpage["text"]:
        texts.append(personality_subpage["text"])
    if not texts and not gags:
        return None
    personality = "\n\n".join(texts)
    speech = [s for s in _sentences(personality + " " + " ".join(gags)) if _SPEECH_HINT.search(s)]
    return {
        "name": rec["title"],
        "personality": personality[:max_personality_chars].rsplit(" ", 1)[0] if len(personality) > max_personality_chars else personality,
        "speech_cues": speech[:max_speech],
        "running_gags": "\n".join(gags)[:800],
    }


def build_voice_cards(articles: list[dict]) -> dict[str, dict]:
    subpages = {a["title"]: a for a in articles if a["canon"] and a["kind"] == "subpage"}
    cards: dict[str, dict] = {}
    for a in articles:
        if not (a["canon"] and a["kind"] == "character"):
            continue
        card = build_voice_card(a, subpages.get(f"{a['title']}/Personality"))
        if card:
            cards[a["title"]] = card
    return cards


def laughter_style_note(articles: list[dict], max_chars: int = 1200) -> str:
    for a in articles:
        if a["title"] == "Laughter Style":
            return a["text"][:max_chars]
    return ""


def save_voice_cards(cards: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cards, f, ensure_ascii=False, indent=1)


def load_voice_cards(path: str | Path) -> dict[str, dict]:
    p = Path(path)
    if not p.exists():
        return {}
    with open(p, encoding="utf-8") as f:
        return json.load(f)
