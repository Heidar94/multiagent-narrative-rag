"""Calibración humana del juez: textos ciegos, plantillas de anotación, kappa y tablas por escenario."""
import csv
import json

from src.eval.agreement import compute_agreement
from src.eval.blind import collect_stories, export_blind
from src.eval.judge import ALL_ITEMS
from src.eval.report import enrich, ranking_check, scenario_table, to_markdown, load_gen_index, load_scores

SCENARIOS = {"s1": {"id": "s1", "capitulo_corte": 10, "premisa": "Una premisa de prueba."}}
CLAIMS = {"Luffy es el capitán.": "APOYADA", "Ace sigue vivo.": "CONTRADICHA", "Nami vio una isla.": "SIN_EVIDENCIA",
          "Zoro duerme.": "APOYADA"}
FLIP = {"APOYADA": "CONTRADICHA", "CONTRADICHA": "APOYADA", "SIN_EVIDENCIA": "SIN_EVIDENCIA"}


def _write_run(results, run="r1"):
    d = results / run
    d.mkdir(parents=True)
    gen, scores = [], []
    for system in ("S0", "S2"):
        gen.append({"scenario_id": "s1", "system": system, "config": "cfgA", "script": f"# Titulo {len(gen)}\n\n## Escena 1 — X [PRESENTE]\n- LUFFY: \"Hola.\"",
                    "plan": None, "report": {"review": {"approved": system == "S2"}, "script_revisions": 1, "history": []},
                    "metrics": {"wall_seconds": 12.5, "calls": 1, "prompt_tokens": 10, "completion_tokens": 5}})
        for judge, flip in (("j1", False), ("j2", True)):
            verdicts = [{"claim": c, "veredicto": FLIP[v] if flip else v, "razon": "r"} for c, v in CLAIMS.items()]
            scores.append({"scenario_id": "s1", "system": system, "config": "cfgA", "judge": judge, "n_claims": 4,
                           "n_contradicted": sum(x["veredicto"] == "CONTRADICHA" for x in verdicts),
                           "contradiction_rate": 0.25, "temporal_violations": 0, "temporal_warnings": 1,
                           "consistency_score": 1.0, "quality_score": 1.0, "style_score": 1.0, "words": 7,
                           "seconds": 12.5, "verdicts": verdicts,
                           "items": {k: (True if flip else k != "alivio_comico") for k in ALL_ITEMS}})
    (d / "gen_cfgA.jsonl").write_text("\n".join(json.dumps(r) for r in gen), encoding="utf-8")
    (d / "scores_cfgA__all.jsonl").write_text("\n".join(json.dumps(r) for r in scores), encoding="utf-8")


def _fill_human(out_dir):
    """Rellena la anotación copiando los veredictos de j1 (un humano perfecto) y añade una omitida en T01."""
    for i, path in enumerate(sorted((out_dir / "annotation").glob("T*.csv"))):
        with open(path, encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            if r["tipo"] == "afirmacion":
                r["humano"] = {"APOYADA": "A", "CONTRADICHA": "C", "SIN_EVIDENCIA": "SE"}[CLAIMS[r["texto"]]]
            elif r["tipo"] == "item":
                r["humano"] = "0" if r["id"] == "alivio_comico" else "1"
            elif r["tipo"] == "omitida" and r["id"] == "O1" and i == 0:
                r["texto"], r["cita"], r["gravedad"], r["humano"] = "Algo omitido", "cita", "alta", "C"
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)


def test_blind_export_hides_system_and_is_reproducible(tmp_path):
    _write_run(tmp_path)
    assert len(collect_stories(tmp_path, ["r1"])) == 2
    res = export_blind(tmp_path, SCENARIOS, ["r1"], "cal", seed=7)
    assert res["n"] == 2
    blind = [p.read_text(encoding="utf-8") for p in sorted((tmp_path / "cal" / "blind").glob("T*.md"))]
    assert all("cfgA" not in t and "S0" not in t and "aprobado" not in t.lower() and "12.5" not in t for t in blind)
    assert all("capítulo 10" in t and "Una premisa de prueba." in t for t in blind)
    with open(tmp_path / "cal" / "annotation" / "T01.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    claims = [r for r in rows if r["tipo"] == "afirmacion"]
    assert {r["texto"] for r in claims} == set(CLAIMS)                 # unión de las afirmaciones de los dos jueces
    assert all(r["humano"] == "" for r in rows)                         # sin veredicto del juez
    assert sum(r["tipo"] == "omitida" for r in rows) == 3 and sum(r["tipo"] == "item" for r in rows) == 14
    # misma semilla -> mismo orden; otra semilla puede cambiarlo, pero la clave siempre describe el orden escrito
    again = export_blind(tmp_path, SCENARIOS, ["r1"], "cal2", seed=7)
    assert [k["sistema"] for k in again["key"]] == [k["sistema"] for k in res["key"]]


def test_agreement_kappa_precision_recall_and_saturation(tmp_path):
    _write_run(tmp_path)
    export_blind(tmp_path, SCENARIOS, ["r1"], "cal", seed=1)
    _fill_human(tmp_path / "cal")
    rep = compute_agreement(tmp_path, tmp_path / "cal" / "annotation", ["r1"])
    by = {j["judge"]: j for j in rep["judges"]}
    j1, j2 = by["j1"], by["j2"]
    assert j1["claim_pairs"] == 8 and j1["kappa_claims_3"] == 1.0 and j1["precision_contradictions"] == 1.0
    assert j1["recall_contradictions"] == round(2 / 3, 4) and j1["human_omitted"] == 1   # 2 detectadas de 3 (1 omitida)
    assert j1["kappa_items_pooled"] == 1.0 and not j1["saturated"]
    assert j2["kappa_claims_3"] < 0.5 and j2["precision_contradictions"] == 0.0
    assert j2["saturated"] and j2["judge_true_rate_items"] == 1.0
    assert j2["judge_unsupported_human"] == {"SE": 2}                                   # SE del juez que el humano también marca SE
    assert (tmp_path / "cal" / "agreement.md").exists() and (tmp_path / "cal" / "disagreements.csv").exists()
    assert any(d["juez"] == "j2" and d["tipo"] == "afirmacion" for d in rep["disagreements"])


def test_scenario_table_and_pessimistic_ranking(tmp_path):
    _write_run(tmp_path)
    rows = load_scores(tmp_path, ["r1"], "j1")
    assert all(r["n_unsupported"] == 1 and r["contradiction_rate_upper"] == 0.5 for r in rows)   # 1 C + 1 SE de 4
    table = scenario_table(rows, load_gen_index(tmp_path, ["r1"]))
    assert list(table["revisor"]) == ["-", "aprobado (1 reesc.)"] and list(table["tasa_cota"]) == [0.5, 0.5]
    assert "| escenario |" in to_markdown(table)
    assert ranking_check(rows)["same_order"] is True
    # puntuaciones antiguas sin los campos nuevos se completan desde los veredictos
    old = {"n_claims": 4, "n_contradicted": 1, "verdicts": [{"veredicto": "SIN_EVIDENCIA"}, {"veredicto": "APOYADA"}]}
    assert enrich(old)["n_unsupported"] == 1 and enrich(old)["contradiction_rate_upper"] == 0.5
