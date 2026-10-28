"""Extracción v2 del volcado XML de One Piece Wiki.

Una sola pasada en streaming que produce:
  * ``onepiece_clean.jsonl``  un registro por artículo (canon marcado, tipo, infobox,
    número de capítulo, arco, personajes del capítulo, enlaces, texto en Markdown).
  * ``articles_metadata.csv`` metadatos para el EDA.
  * ``redirects.json``        alias (redirecciones de ns=0) -> título canónico.
  * ``parsing_summary.json``  contadores del proceso.

Los infoboxes de los personajes principales viven en ``Template:<Nombre> Tabs Top``
(ns=10), no en su página: se leen en la misma pasada y se fusionan al final.
"""
from __future__ import annotations

import json
import os
import re
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime

from tqdm import tqdm

from .canon import canon_status, classify_page
from .cleaner import (
    clean_wikitext,
    extract_categories,
    extract_chapter_characters,
    extract_links,
    split_sections,
)
from .infobox import (
    chapter_arc,
    chapter_number,
    parse_arc_box,
    parse_chapter_box,
    parse_char_box,
)

_TABS_TOP_RE = re.compile(r"^Template:(.+) Tabs Top$")


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _iter_pages(xml_path: str):
    """Genera dicts planos por página y libera memoria del árbol XML."""
    context = ET.iterparse(xml_path, events=("start", "end"))
    root = None
    for event, elem in context:
        if event == "start":
            if root is None:
                root = elem
            continue
        if _local(elem.tag) != "page":
            continue
        page = {"title": "", "ns": "", "id": "", "redirect": None, "text": "", "timestamp": ""}
        for child in elem:
            name = _local(child.tag)
            if name == "title":
                page["title"] = (child.text or "").strip()
            elif name == "ns":
                page["ns"] = (child.text or "").strip()
            elif name == "id":
                page["id"] = (child.text or "").strip()
            elif name == "redirect":
                page["redirect"] = child.get("title") or ""
            elif name == "revision":
                for sub in child:
                    sname = _local(sub.tag)
                    if sname == "text":
                        page["text"] = sub.text or ""
                    elif sname == "timestamp":
                        page["timestamp"] = sub.text or ""
        yield page
        elem.clear()
        if root is not None:
            root.clear()


def build_record(page: dict, min_char_length: int = 150) -> tuple[dict | None, str]:
    """Convierte una página ns=0 en registro. Devuelve ``(registro|None, motivo_descarte)``."""
    title, raw = page["title"], page["text"]
    categories = extract_categories(raw)
    canon, reason = canon_status(title, categories)

    char_box = parse_char_box(raw)
    chapter_box = parse_chapter_box(raw)
    arc_box = parse_arc_box(raw)
    kind = classify_page(title, char_box is not None, arc_box is not None, chapter_box is not None)

    clean = clean_wikitext(raw)
    if kind != "chapter" and len(clean) < min_char_length:
        return None, "short"

    num = chapter_number(title)
    record = {
        "id": page["id"],
        "title": title,
        "kind": kind,
        "canon": canon,
        "non_canon_reason": reason,
        "parent": title.split("/")[0] if "/" in title else None,
        "chapter": num,
        "chapter_title": (chapter_box or {}).get("title") if num else None,
        "arc": chapter_arc(raw) if num else None,
        "arc_links": arc_box,
        "characters": extract_chapter_characters(raw) if num else [],
        "infobox": char_box,
        "categories": categories,
        "links": extract_links(raw),
        "url": f"https://onepiece.fandom.com/wiki/{title.replace(' ', '_')}",
        "timestamp": page["timestamp"],
        "raw_char_len": len(raw),
        "clean_char_len": len(clean),
        "clean_word_len": len(clean.split()),
        "text": clean,
    }
    return record, ""


def _merge_tabs_top(jsonl_path: str, tabs_infobox: dict[str, dict]) -> int:
    """Asigna a cada personaje su infobox de ``Template:X Tabs Top`` (reescribe el JSONL)."""
    merged = 0
    tmp = jsonl_path + ".tmp"
    with open(jsonl_path, encoding="utf-8") as fin, open(tmp, "w", encoding="utf-8") as fout:
        for line in fin:
            rec = json.loads(line)
            if rec["infobox"] is None and rec["title"] in tabs_infobox:
                rec["infobox"] = tabs_infobox[rec["title"]]
                if rec["kind"] in ("other", "subpage"):
                    rec["kind"] = "character"
                merged += 1
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
    os.replace(tmp, jsonl_path)
    return merged


def extract_and_clean_dataset(
    xml_path: str = "recursos/onepiece_pages_current.xml",
    output_jsonl: str = "data/onepiece_clean.jsonl",
    output_metadata_csv: str = "data/articles_metadata.csv",
    redirects_json: str = "data/redirects.json",
    summary_json: str = "data/parsing_summary.json",
    min_char_length: int = 150,
    max_pages: int | None = None,
) -> dict:
    """Pasada única sobre el volcado. ``max_pages`` limita los artículos escritos (pruebas)."""
    import pandas as pd

    os.makedirs(os.path.dirname(output_jsonl) or ".", exist_ok=True)
    print(f"[{datetime.now():%H:%M:%S}] Procesando {xml_path}...")

    ns_counts: Counter = Counter()
    discarded: Counter = Counter()
    kinds: Counter = Counter()
    redirects: dict[str, str] = {}
    tabs_infobox: dict[str, dict] = {}
    meta_rows: list[dict] = []
    total_seen = n_redirects = n_written = 0

    with open(output_jsonl, "w", encoding="utf-8") as fout:
        for page in tqdm(_iter_pages(xml_path), desc="Páginas XML", unit=" pag"):
            total_seen += 1
            ns_counts[page["ns"] or "unknown"] += 1

            if page["redirect"] is not None:
                n_redirects += 1
                if page["ns"] == "0" and page["redirect"]:
                    redirects[page["title"]] = page["redirect"].split("#")[0].strip()
                continue

            if page["ns"] == "10":
                m = _TABS_TOP_RE.match(page["title"])
                if m:
                    box = parse_char_box(page["text"])
                    if box is not None:
                        tabs_infobox[m.group(1)] = box
                continue

            if page["ns"] != "0":
                continue

            record, why = build_record(page, min_char_length)
            if record is None:
                discarded[why] += 1
                continue
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            n_written += 1
            meta_rows.append({
                "id": record["id"], "title": record["title"], "kind": record["kind"],
                "canon": record["canon"], "chapter": record["chapter"], "arc": record["arc"],
                "categories": ";".join(record["categories"]),
                "num_categories": len(record["categories"]),
                "raw_chars": record["raw_char_len"], "clean_chars": record["clean_char_len"],
                "clean_words": record["clean_word_len"], "url": record["url"],
            })
            if max_pages and n_written >= max_pages:
                print(f"\nLímite de prueba alcanzado: {max_pages} artículos.")
                break

    merged = _merge_tabs_top(output_jsonl, tabs_infobox)
    # El kind de los personajes fusionados cambia: se refleja en el CSV
    if merged:
        char_titles = set(tabs_infobox)
        for row in meta_rows:
            if row["title"] in char_titles and row["kind"] in ("other", "subpage"):
                row["kind"] = "character"

    for row in meta_rows:
        kinds[row["kind"] + ("" if row["canon"] else ":non_canon")] += 1

    pd.DataFrame(meta_rows).to_csv(output_metadata_csv, index=False, encoding="utf-8")
    with open(redirects_json, "w", encoding="utf-8") as f:
        json.dump(redirects, f, ensure_ascii=False, indent=0)

    summary = {
        "total_pages_seen": total_seen,
        "namespace_distribution": dict(ns_counts),
        "total_redirects": n_redirects,
        "redirects_ns0": len(redirects),
        "articles_processed_valid": n_written,
        "articles_discarded_short": discarded.get("short", 0),
        "kinds": dict(kinds),
        "canon_articles": sum(1 for r in meta_rows if r["canon"]),
        "non_canon_articles": sum(1 for r in meta_rows if not r["canon"]),
        "infobox_merged_from_tabs_top": merged,
        "output_jsonl": output_jsonl,
        "output_metadata_csv": output_metadata_csv,
    }
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n[{datetime.now():%H:%M:%S}] Extracción completada")
    print(f" - Páginas examinadas:        {total_seen:,}")
    print(f" - Artículos escritos:        {n_written:,} (canon: {summary['canon_articles']:,})")
    print(f" - Capítulos:                 {kinds.get('chapter', 0):,}")
    print(f" - Personajes con infobox:    {kinds.get('character', 0):,}")
    print(f" - Infoboxes de Tabs Top:     {merged:,}")
    print(f" - Redirecciones (alias):     {len(redirects):,}")
    return summary


if __name__ == "__main__":
    extract_and_clean_dataset()
