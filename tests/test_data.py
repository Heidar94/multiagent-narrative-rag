from src.data.canon import canon_status, classify_page
from src.data.chunker import build_chunks, pack_paragraphs
from src.data.cleaner import (clean_wikitext, extract_categories, extract_chapter_characters,
                              extract_links, split_sections)
from src.data.infobox import chapter_arc, is_present_note, parse_char_box


def test_clean_keeps_template_text_and_drops_qref():
    raw = "'''Roger''' was {{Nihongo|Gold Roger|ゴールド|G}}{{Qref|name=x|chap=1|note}} the [[Pirate King|king]]. {{B}}5,000"
    out = clean_wikitext(raw)
    assert "Gold Roger" in out and "Qref" not in out and "king" in out and "฿5,000" in out
    assert "  " not in out and "()" not in out


def test_clean_nested_templates_no_gaps():
    out = clean_wikitext("He is {{Sort}}the {{W|combatant{{Qref|a}}}} of crew.")
    assert out == "He is the combatant of crew."


def test_chartable_rendered_and_parsed():
    raw = """==Characters==
{| class="CharTable"
!colspan="2"| [[Pirate]]s
|-
|
;[[Red Hair Pirates]]
*[[Shanks]]
*[[Gol D. Roger|Gold Roger]] ''(flashback)''
|}"""
    chars = extract_chapter_characters(raw)
    assert [c["name"] for c in chars] == ["Shanks", "Gol D. Roger"]
    assert chars[1]["note"] == "flashback" and chars[0]["group"] == "Red Hair Pirates"
    assert "Characters: Shanks; Gol D. Roger (flashback)" in clean_wikitext(raw)


def test_links_categories():
    raw = "[[A|x]] [[B#sec]] [[File:x.png|y]] [[de:Foo]] [[Category:Humans]] [[Category:Humans]]"
    assert extract_links(raw) == ["A", "B"]
    assert extract_categories(raw) == ["Humans"]


def test_char_box_parsing():
    raw = """{{Char Box
|first = [[Chapter 12]]; [[Episode 3]]{{Qref|chap=2}}
|affiliation = [[A Crew]]; [[Old Crew]] (former)<br />[[Third]]
|status = 2
|alias = {{Nihongo|Gold|ゴ|G}}; Other (VIZ)
}}
Text"""
    box = parse_char_box(raw)
    assert box["status"] == "deceased" and box["debut_chapter"] == 12
    assert box["affiliations"] == [{"name": "A Crew", "former": False}, {"name": "Old Crew", "former": True},
                                   {"name": "Third", "former": False}]
    assert box["aliases"] == ["Gold", "Other"]
    assert parse_char_box("no box here") is None


def test_canon_filter():
    assert canon_status("Episode 5", [])[0] is False
    assert canon_status("Luffy", ["Merchandise"])[1] == "merchandise"
    # Un personaje canon con una categoría suelta Non-Canon sigue siendo canon
    assert canon_status("Roronoa Zoro", ["Humans", "Male Characters", "Swordsmen", "Non-Canon First Mates"])[0]
    assert not canon_status("Gowns Brothers", ["Non-Canon Humans", "Non-Canon Male Characters"])[0]
    assert classify_page("Chapter 1", False, False, True) == "chapter"
    assert classify_page("X/Personality", False, False, False) == "subpage"


def test_records(articles):
    by = {a["title"]: a for a in articles}
    ch = by["Chapter 6"]
    assert ch["kind"] == "chapter" and ch["chapter"] == 6 and ch["arc"] == "Test Arc"
    assert [c["note"] for c in ch["characters"]] == ["", "flashback", ""]
    assert "Characters:" in ch["text"]
    assert by["Portgas D. Ace"]["infobox"]["status"] == "deceased"
    assert not by["Episode 1"]["canon"]
    assert by["Monkey D. Luffy/Personality"]["kind"] == "subpage"
    assert is_present_note("") and not is_present_note("flashback; vision")
    assert chapter_arc("... {{Foo Arc}}") == "Foo Arc"


def test_chunker_temporal_metadata(articles):
    chunks = list(build_chunks(articles, ["appearance", "personality"], ["personality"], 60))
    ids = {c.id for c in chunks}
    assert not any("Spoiler about late" in c.text for c in chunks)  # History no se indexa
    chapters = [c for c in chunks if c.metadata["doc_type"] == "chapter"]
    assert {c.metadata["chapter"] for c in chapters} == {1, 5, 6}
    assert any(c.metadata["section"] == "Characters" for c in chapters)
    yamato = [c for c in chunks if c.metadata.get("title") == "Yamato"]
    assert yamato and all(c.metadata["chapter"] == 9 for c in yamato)
    sub = [c for c in chunks if c.metadata.get("kind") == "subpage"]
    assert sub and sub[0].metadata["title"] == "Monkey D. Luffy"
    assert len(ids) == len(chunks)  # ids únicos
    assert not any("anime episode" in c.text for c in chunks)  # no-canon fuera


def test_pack_paragraphs_splits_giant():
    big = " ".join(f"Sentence number {i}." for i in range(100))
    groups = pack_paragraphs([big], 50)
    assert len(groups) > 3 and all(len(g.split()) <= 55 for g in groups)


def test_split_sections_paths():
    md = "intro\n\n## A\nbody a\n\n### B\nbody b\n\n## C\nbody c"
    secs = split_sections(md)
    assert [s["path"] for s in secs] == ["", "A", "A > B", "C"]


def test_chunk_ids_unique_even_when_slugs_collide():
    big = "Texto de la sección con bastante contenido para superar el filtro. " * 3
    md = "## Appearance\n" + big + "\n\n### After the Timeskip A\n" + big + "\n\n### After the Timeskip B\n" + big
    rec = {"id": "9", "title": "X", "kind": "character", "canon": True, "text": md,
           "infobox": {"debut_chapter": 1}, "chapter": None, "parent": None}
    chunks = list(build_chunks([rec], ["appearance"], [], 40))
    ids = [c.id for c in chunks]
    assert len(chunks) >= 3 and len(set(ids)) == len(ids)
