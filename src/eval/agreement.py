"""Acuerdo entre la anotación humana (``annotation/T??.csv``) y cada juez candidato (kappa de Cohen).

Mide, por juez: kappa de los veredictos de las afirmaciones (A/C/SE y C frente al resto), precisión y recall al detectar
contradicciones (el recall incluye las que el humano añadió como «omitidas»), qué hace el humano con las afirmaciones que
el juez marcó SIN_EVIDENCIA, y kappa de los 14 ítems binarios (con la tasa de «true» del juez para detectar saturación).
Las afirmaciones se emparejan por texto; solo cuentan las filas que el humano ha rellenado.
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

from .blind import _norm
from .judge import ALL_ITEMS
from .report import load_scores
from .stats import cohen_kappa

VERDICT_TO_LABEL = {"APOYADA": "A", "CONTRADICHA": "C", "SIN_EVIDENCIA": "SE"}


def _kappa(a: list, b: list) -> float | None:
    return round(cohen_kappa(a, b), 4) if len(a) >= 2 else None


def read_annotation(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return [{k: (v or "").strip() for k, v in row.items()} for row in csv.DictReader(f)]


def read_key(path: Path) -> dict[str, tuple[str, str, str]]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {r["id"]: (r["escenario"], r["sistema"], r["configuracion"]) for r in csv.DictReader(f)}


def _agree_for_judge(judge: str, annotations: dict[str, list[dict]], key: dict, scores: dict) -> dict:
    claim_h, claim_j, rows_dis = [], [], []
    se_human = Counter()
    item_h: dict[str, list[int]] = {k: [] for k in ALL_ITEMS}
    item_j: dict[str, list[int]] = {k: [] for k in ALL_ITEMS}
    omitted = 0
    texts = 0
    for tid, ann in annotations.items():
        score = scores.get((*key[tid], judge)) if tid in key else None
        if not score:
            continue
        texts += 1
        human = {_norm(r["texto"]): r for r in ann if r["tipo"] == "afirmacion" and r["humano"].upper() in VERDICT_TO_LABEL.values()}
        for v in score.get("verdicts") or []:
            h = human.get(_norm(v["claim"]))
            if not h:
                continue
            hl, jl = h["humano"].upper(), VERDICT_TO_LABEL.get(v["veredicto"], "SE")
            claim_h.append(hl)
            claim_j.append(jl)
            if jl == "SE":
                se_human[hl] += 1
            if hl != jl:
                rows_dis.append({"texto": tid, "tipo": "afirmacion", "elemento": v["claim"], "humano": hl, "veredicto_juez": jl,
                                 "razon_juez": v.get("razon", "")})
        omitted += sum(1 for r in ann if r["tipo"] == "omitida" and (r["texto"] or r["cita"]))
        for r in ann:
            if r["tipo"] == "item" and r["humano"] in ("0", "1") and r["id"] in ALL_ITEMS:
                jv = (score.get("items") or {}).get(r["id"])
                if jv is None:
                    continue
                item_h[r["id"]].append(int(r["humano"]))
                item_j[r["id"]].append(int(bool(jv)))
                if int(r["humano"]) != int(bool(jv)):
                    rows_dis.append({"texto": tid, "tipo": "item", "elemento": r["id"], "humano": r["humano"],
                                     "veredicto_juez": int(bool(jv)), "razon_juez": ""})
    tp = sum(h == "C" and j == "C" for h, j in zip(claim_h, claim_j))
    judge_c, human_c = sum(j == "C" for j in claim_j), sum(h == "C" for h in claim_h) + omitted
    all_h = [x for k in ALL_ITEMS for x in item_h[k]]
    all_j = [x for k in ALL_ITEMS for x in item_j[k]]
    return {
        "judge": judge, "texts": texts, "claim_pairs": len(claim_h),
        "kappa_claims_3": _kappa(claim_h, claim_j),
        "kappa_claims_contradiction": _kappa([h == "C" for h in claim_h], [j == "C" for j in claim_j]),
        "precision_contradictions": round(tp / judge_c, 4) if judge_c else None,
        "recall_contradictions": round(tp / human_c, 4) if human_c else None,
        "human_omitted": omitted,
        "judge_unsupported": sum(se_human.values()), "judge_unsupported_human": dict(se_human),
        "kappa_items_pooled": _kappa(all_h, all_j),
        "kappa_items": {k: _kappa(item_h[k], item_j[k]) for k in ALL_ITEMS},
        "judge_true_rate_items": round(sum(all_j) / len(all_j), 4) if all_j else None,
        "saturated": bool(all_j) and sum(all_j) / len(all_j) >= 0.95,
        "disagreements": rows_dis,
    }


def runs_from_key(path: Path) -> list[str]:
    """Ejecuciones de las que salen los textos de ``blind_key.csv`` (sin repetidos, en orden)."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(dict.fromkeys(r["run"] for r in csv.DictReader(f) if r.get("run")))


def compute_agreement(results_dir: Path, annotations_dir: Path, runs: list[str] | None = None,
                      key_path: Path | None = None, judge: str | None = None, out_dir: Path | None = None) -> dict:
    annotations_dir = Path(annotations_dir)
    out_dir = Path(out_dir) if out_dir else annotations_dir.parent
    key_file = Path(key_path) if key_path else out_dir / "blind_key.csv"
    key = read_key(key_file)
    runs = runs or runs_from_key(key_file)
    annotations = {p.stem: read_annotation(p) for p in sorted(annotations_dir.glob("T*.csv"))}
    rows = load_scores(Path(results_dir), runs, judge)
    judges = sorted({r["judge"] for r in rows})
    scores = {(r["scenario_id"], r["system"], r.get("config", ""), r["judge"]): r for r in rows}
    results = [_agree_for_judge(j, annotations, key, scores) for j in judges]
    report = {"judges": results, "n_texts_annotated": sum(
        any(r["humano"] for r in ann if r["tipo"] in ("afirmacion", "item")) for ann in annotations.values())}
    out_dir.mkdir(parents=True, exist_ok=True)
    dis = [{"juez": r["judge"], **d} for r in results for d in r.pop("disagreements")]
    with open(out_dir / "disagreements.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["juez", "texto", "tipo", "elemento", "humano", "veredicto_juez", "razon_juez"])
        w.writeheader()
        for d in dis:
            w.writerow(d)
    (out_dir / "agreement.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "agreement.md").write_text(_markdown(report), encoding="utf-8")
    report["disagreements"] = dis
    return report


def _markdown(report: dict) -> str:
    f = lambda v: "—" if v is None else (f"{v:.2f}" if isinstance(v, float) else str(v))  # noqa: E731
    lines = [f"Textos anotados: {report['n_texts_annotated']}\n",
             "| Juez | Pares de afirmaciones | κ (A/C/SE) | κ (C frente al resto) | Precisión C | Recall C | κ ítems | Satura |",
             "|---|---|---|---|---|---|---|---|"]
    for r in report["judges"]:
        lines.append(f"| {r['judge']} | {r['claim_pairs']} | {f(r['kappa_claims_3'])} | {f(r['kappa_claims_contradiction'])} | "
                     f"{f(r['precision_contradictions'])} | {f(r['recall_contradictions'])} | {f(r['kappa_items_pooled'])} | "
                     f"{'sí' if r['saturated'] else 'no'} |")
    lines.append("\nAfirmaciones SIN_EVIDENCIA del juez, según el humano: " + "; ".join(
        f"{r['judge']}: {r['judge_unsupported_human'] or 'ninguna'}" for r in report["judges"]) + "\n")
    return "\n".join(lines)
