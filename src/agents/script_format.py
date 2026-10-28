"""Parser del guion de manga generado (formato de ``prompts/formato_guion.md``)."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

_SCENE_RE = re.compile(r"^#{1,3}\s*Escena\s*(\d+)\s*[—–\-:]?\s*(.*)$", re.IGNORECASE)
_TAG_RE = re.compile(r"\[\s*(PRESENTE|FLASHBACK)\s*\]", re.IGNORECASE)
_LINE_RE = re.compile(r"^\s*[-*•]\s*\**\s*([^:*\"«]{1,40}?)\s*\**\s*:\s*\**\s*(.*)$")
_NON_SPEAKERS = {"SFX", "NARRACIÓN", "NARRACION", "NARRADOR", "TEXTO", "CAJA", "ONOMATOPEYA", "ONOMATOPEYAS"}


@dataclass
class Scene:
    number: int
    heading: str
    flashback: bool
    speakers: list[str] = field(default_factory=list)
    lines: list[tuple[str, str]] = field(default_factory=list)  # (emisor, texto)
    body: str = ""


def parse_script(text: str) -> list[Scene]:
    """Divide el guion en escenas con su etiqueta temporal y sus emisores."""
    scenes: list[Scene] = []
    cur: Scene | None = None
    buf: list[str] = []

    def close() -> None:
        if cur is not None:
            cur.body = "\n".join(buf)

    for line in text.splitlines():
        sm = _SCENE_RE.match(line.strip())
        if sm:
            close()
            tag = _TAG_RE.search(line)
            cur = Scene(number=int(sm.group(1)), heading=_TAG_RE.sub("", sm.group(2)).strip(),
                        flashback=bool(tag and tag.group(1).upper() == "FLASHBACK"))
            scenes.append(cur)
            buf = []
            continue
        if cur is None:
            continue
        buf.append(line)
        lm = _LINE_RE.match(line)
        if lm:
            who = lm.group(1).strip().strip("*").strip()
            if who.upper() in _NON_SPEAKERS:
                cur.lines.append((who.upper(), lm.group(2).strip()))
                continue
            cur.lines.append((who, lm.group(2).strip()))
            if who not in cur.speakers:
                cur.speakers.append(who)
    close()
    return scenes


def word_count(text: str) -> int:
    return len(re.findall(r"\w+", text, flags=re.UNICODE))


def looks_like_script(text: str) -> bool:
    return bool(re.search(r"^#{1,3}\s*Escena\s*\d+", text, re.IGNORECASE | re.MULTILINE))
