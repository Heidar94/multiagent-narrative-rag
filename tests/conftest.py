"""Fixtures: un mini-universo de One Piece sintético (3 capítulos, 4 personajes) en memoria."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config  # noqa: E402
from src.data.extractor import build_record  # noqa: E402
from src.kg.build_graph import build_graph  # noqa: E402
from src.kg.queries import KnowledgeGraph  # noqa: E402

CHAR_BOX = """{{Char Box
|first = [[Chapter %d]]; [[Episode 1]]{{Qref|name=debut|chap=%d|Debut.}}
|affiliation = [[%s]];{{Qref|name=debut}} [[Will of D.|Clan of D.]] (former)
|status = %s
|alias = {{Nihongo|%s|ジ|Ji}}
}}
"""

B = "'''"


def _char(title, debut, org, status, alias):
    body = (
        f"{B}{title}{B} is a [[pirate]].\n\n==Appearance==\nA tall person with a very long description of clothes "
        "and hair that goes on for a while so the page is not short enough to be discarded by the length filter.\n\n"
        f"==Personality==\n{title} is cheerful and says \"Shishishi!\" when laughing.\n\n"
        "==History==\nSpoiler about late events."
    )
    return {"id": title, "title": title, "text": CHAR_BOX % (debut, debut, org, status, alias) + body,
            "ns": "0", "redirect": None, "timestamp": ""}


def _chapter(n, title, chars_table, arc="Test Arc"):
    text = (
        "{{Chapter Box\n| title = %s\n| ename = %s\n}}\n" % (title, title)
        + f'{B}Chapter {n}{B} is titled "{title}".\n\n'
        + f"==Short Summary==\nIn chapter {n}, [[Luffy]] fights bravely. [[Ace]] watches.\n\n"
        + "==Long Summary==\n[[Monkey D. Luffy|Luffy]] arrives at the island. He meets [[Nami]] and they argue "
        + "about food.\n\nLater [[Portgas D. Ace]] appears and smiles at his brother.\n\n"
        + "==Quick Reference==\n===Chapter Notes===\n*Luffy eats a lot.\n*Ace appears.\n\n===Characters===\n"
        + '{| class="CharTable"\n!colspan="2"| [[Pirate]]s\n|-\n|\n;[[Straw Hat Pirates]]\n'
        + chars_table + "\n|}\n\n==Site Navigation==\n{{" + arc + "}}\n"
    )
    return {"id": f"c{n}", "title": f"Chapter {n}", "ns": "0", "redirect": None, "timestamp": "", "text": text}


@pytest.fixture(scope="session")
def articles():
    pages = [
        _char("Monkey D. Luffy", 1, "Straw Hat Pirates", "", "Luffy-tarou"),
        _char("Nami", 3, "Straw Hat Pirates", "", "Cat Burglar"),
        _char("Portgas D. Ace", 5, "Whitebeard Pirates", "2", "Fire Fist"),
        _char("Yamato", 9, "Beasts Pirates", "", "Oni Princess"),
        _chapter(1, "Romance Dawn", "*[[Monkey D. Luffy]]\n*[[Nami]] ''(cover)''"),
        _chapter(5, "Fire Fist", "*[[Monkey D. Luffy]]\n*[[Portgas D. Ace]]"),
        _chapter(6, "Last Day", "*[[Monkey D. Luffy]]\n*[[Portgas D. Ace]] ''(flashback)''\n*[[Nami]]"),
        {"id": "p1", "title": "Monkey D. Luffy/Personality", "ns": "0", "redirect": None, "timestamp": "",
         "text": "Luffy is carefree and loud. " * 20},
        {"id": "x1", "title": "Episode 1", "ns": "0", "redirect": None, "timestamp": "",
         "text": "An anime episode. " * 30},
    ]
    recs = []
    for p in pages:
        rec, _ = build_record(p, min_char_length=50)
        assert rec is not None, p["title"]
        recs.append(rec)
    return recs


@pytest.fixture(scope="session")
def redirects():
    return {"Luffy": "Monkey D. Luffy", "Ace": "Portgas D. Ace"}


@pytest.fixture(scope="session")
def kg(articles, redirects):
    return KnowledgeGraph(build_graph(articles, redirects, {"death_chapter": {"Portgas D. Ace": 6}}))


@pytest.fixture(scope="session")
def cfg():
    c = load_config()
    c["retrieval"]["embedder"] = "hash"
    c["retrieval"]["backend"] = "memory"
    return c
