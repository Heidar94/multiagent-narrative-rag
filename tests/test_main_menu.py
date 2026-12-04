"""Menú principal (``python main.py``): navegación, comprobaciones previas y llamadas a los comandos."""
import copy
import csv
import json

import pytest

from src.cli_menu import _pick_many
from src.eval.blind import export_blind, has_annotations
from src.main_menu import list_runs, run_main_menu


@pytest.fixture()
def mcfg(cfg, tmp_path):
    """Configuración con todas las rutas dentro de tmp_path (nada existe todavía)."""
    c = copy.deepcopy(cfg)
    for key, val in c["paths"].items():
        c["paths"][key] = str(tmp_path / val)
    return c


def _touch(cfg, *keys, content="x"):
    for k in keys:
        p = __import__("pathlib").Path(cfg["paths"][k])
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")


def _ready(cfg):
    """Corpus, grafo, índice y metadatos presentes."""
    _touch(cfg, "xml", "articles", "kg", "summary", "metadata_csv")
    idx = __import__("pathlib").Path(cfg["paths"]["index_dir"])
    idx.mkdir(parents=True, exist_ok=True)
    (idx / "chroma").write_text("x", encoding="utf-8")


class Session:
    """Entradas guionizadas + registro de salida y de llamadas a los comandos."""

    def __init__(self, inputs, lm=(True, "ok")):
        self.inputs, self.printed, self.calls, self.lm = iter(inputs), [], [], lm

    def read(self, _prompt):
        return next(self.inputs)

    def out(self, text):
        self.printed.append(str(text))

    def command(self, name, fail=None):
        def fn(args, cfg):
            self.calls.append((name, args))
            if fail:
                raise fail
        return fn

    def start(self, cfg, names=None, fail=None):
        names = names or ["ingest", "eda", "build_kg", "index", "models", "pilot", "generate", "evaluate", "export",
                          "agreement", "validate_scenarios", "stats"]
        commands = {n: self.command(n, (fail or {}).get(n)) for n in names}
        run_main_menu(cfg, commands, self.read, self.out, lm_check=lambda _c: self.lm)

    @property
    def text(self):
        return "\n".join(self.printed)

    def called(self, name):
        return [a for n, a in self.calls if n == name]


def _run_dir(cfg, name, gen=True, scores_judges=()):
    d = __import__("pathlib").Path(cfg["paths"]["results"]) / name
    d.mkdir(parents=True)
    if gen:
        (d / "gen_cfgA.jsonl").write_text(json.dumps({"scenario_id": "s1", "system": "S0", "config": "cfgA", "script": "# T\n\n## Escena 1 — X [PRESENTE]\n- LUFFY: \"Hola.\"", "report": {}, "metrics": {}}) + "\n", encoding="utf-8")
    for j in scores_judges:
        (d / f"scores_cfgA__{j}.jsonl").write_text(json.dumps({"scenario_id": "s1", "system": "S0", "config": "cfgA", "judge": j, "n_claims": 2, "n_contradicted": 0, "contradiction_rate": 0.0, "verdicts": []}) + "\n", encoding="utf-8")
    return d


def test_pick_many_ranges():
    opts = [str(i) for i in range(1, 8)]
    assert _pick_many(opts, "2-4") == ["2", "3", "4"]
    assert _pick_many(opts, "1, 3-4 7") == ["1", "3", "4", "7"]
    assert _pick_many(opts, "4-2") == [] and _pick_many(opts, "0") == [] and _pick_many(opts, "8") == [] and _pick_many(opts, "a-3") == []


def test_menu_shows_status_and_quits(mcfg):
    s = Session(["0"], lm=(False, "sin conexión"))
    s.start(mcfg)
    assert "corpus ✘" in s.text and "grafo ✘" in s.text and "LM Studio ✘" in s.text and "¿Qué quieres hacer?" in s.text
    assert s.calls == []
    _ready(mcfg)
    s = Session(["0"])
    s.start(mcfg)
    assert "corpus ✔" in s.text and "grafo ✔" in s.text and "índice ✔" in s.text


def test_graph_action_light_and_full(mcfg):
    _ready(mcfg)
    # "solo grafo y resúmenes": conserva fichas de voz y chunks
    s = Session(["6", "2", "1", "0", "0"])
    s.start(mcfg)
    a = s.called("build_kg")[0]
    assert a.no_voice_cards is True and a.no_chunks is True
    # "todo": pide confirmación porque sobrescribe las fichas de voz; si se dice que no, no hace nada
    s = Session(["6", "2", "2", "n", "0", "0"])
    s.start(mcfg)
    assert s.called("build_kg") == []
    s = Session(["6", "2", "2", "s", "0", "0"])
    s.start(mcfg)
    a = s.called("build_kg")[0]
    assert a.no_voice_cards is False and a.no_chunks is False


def test_eda_offers_to_extract_corpus_first(mcfg):
    _touch(mcfg, "xml")                         # hay XML pero no resumen ni metadatos
    s = Session(["6", "1", "s", "0", "0"])
    s.start(mcfg)
    assert [n for n, _ in s.calls] == ["ingest", "eda"]
    s = Session(["6", "1", "n", "0", "0"])      # si se rechaza, no se lanza nada
    s.start(mcfg)
    assert s.calls == [] and "EDA necesita" in s.text


def test_errors_do_not_close_the_menu(mcfg):
    _ready(mcfg)
    s = Session(["6", "1", "6", "5", "0", "0"])
    s.start(mcfg, fail={"eda": RuntimeError("boom"), "validate_scenarios": SystemExit(1)})
    assert "Error: RuntimeError: boom" in s.text and "terminó con errores" in s.text
    assert s.text.count("¿Qué quieres hacer?") >= 2 and [n for n, _ in s.calls] == ["eda", "validate_scenarios"]


def test_generate_needs_graph_and_index(mcfg):
    s = Session(["1", "0"])
    s.start(mcfg)
    assert "falta el grafo" in s.text and "falta el índice" in s.text and s.calls == []
    _ready(mcfg)
    s = Session(["1", "0"])
    s.start(mcfg)
    assert s.called("generate")[0].interactive is True
    # sin LM Studio avisa y pide confirmación
    s = Session(["1", "n", "0"], lm=(False, "sin conexión"))
    s.start(mcfg)
    assert "LM Studio no responde" in s.text and s.called("generate") == []


def test_evaluate_flow(mcfg):
    _ready(mcfg)
    _run_dir(mcfg, "r1")
    s = Session(["2", "1", "", "", "", "0"])     # ejecución 1, único archivo, juez y backend por defecto
    s.start(mcfg)
    a = s.called("evaluate")[0]
    assert a.gen.endswith("gen_cfgA.jsonl") and a.judge == mcfg["llm"]["judge"] and a.backend == mcfg["retrieval"]["backend"]


def test_stats_flow_multi_runs_and_judge(mcfg):
    _run_dir(mcfg, "r2", gen=False, scores_judges=("j1", "j2"))
    _run_dir(mcfg, "r10", gen=False, scores_judges=("j1",))
    assert [r["name"] for r in list_runs(mcfg)] == ["r2", "r10"]            # orden natural, no alfabético
    s = Session(["3", "1-2", "", "0"])            # dos ejecuciones; juez por defecto (el 1.º real: j1)
    s.start(mcfg)
    a = s.called("stats")[0]
    assert a.run == ["r2", "r10"] and a.judge == "j1"


def test_calibration_create_and_agreement_flows(mcfg):
    _run_dir(mcfg, "r1", scores_judges=("j1",))
    s = Session(["5", "1", "1", "", "", "", "0", "0"])   # ejecución 1, nombre y semilla por defecto, todas las historias
    s.start(mcfg)
    a = s.called("export")[0]
    assert a.blind is True and a.out == "calibracion" and a.run == ["r1"] and a.seed == 42 and "No abras blind_key.csv" in s.text
    # crear la carpeta de verdad, sin anotaciones: el acuerdo avisa
    res = export_blind(__import__("pathlib").Path(mcfg["paths"]["results"]), {"s1": {"capitulo_corte": 1, "premisa": "p"}}, ["r1"], "calibracion")
    assert res["n"] == 1
    s = Session(["5", "2", "", "0", "0"])
    s.start(mcfg)
    assert "Aún no hay ninguna anotación" in s.text and s.called("agreement") == []
    # con una anotación rellenada llama a agreement (las ejecuciones salen de blind_key.csv) y no deja sobrescribir
    ann = __import__("pathlib").Path(mcfg["paths"]["results"]) / "calibracion" / "annotation" / "T01.csv"
    rows = list(csv.DictReader(open(ann, encoding="utf-8-sig", newline="")))
    rows[-1]["humano"] = "1"
    with open(ann, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    assert has_annotations(ann.parent.parent)
    s = Session(["5", "2", "", "", "0", "0"])
    s.start(mcfg)
    b = s.called("agreement")[0]
    assert b.annotations.endswith("annotation") and b.runs is None and b.judge is None
    s = Session(["5", "1", "1", "", "0", "0"])      # mismo nombre: se niega y no llama a export
    s.start(mcfg)
    assert "ya tiene anotaciones" in s.text and s.called("export") == []
    with pytest.raises(ValueError, match="anotaciones"):
        export_blind(__import__("pathlib").Path(mcfg["paths"]["results"]), {}, ["r1"], "calibracion")
    assert export_blind(__import__("pathlib").Path(mcfg["paths"]["results"]), {}, ["r1"], "calibracion", force=True)["n"] == 1


def test_build_kg_keeps_voice_cards_and_makes_backups(articles, redirects, mcfg):
    import pathlib

    from src.pipeline import step_build_kg

    p = {k: pathlib.Path(v) for k, v in mcfg["paths"].items()}
    p["articles"].parent.mkdir(parents=True, exist_ok=True)
    p["articles"].write_text("\n".join(json.dumps(a) for a in articles), encoding="utf-8")
    p["redirects"].write_text(json.dumps(redirects), encoding="utf-8")
    p["voice_cards"].write_text('{"editado": "a mano"}', encoding="utf-8")
    info = step_build_kg(mcfg, voice_cards=False)
    assert info["voice_cards"] == "conservadas" and p["voice_cards"].read_text(encoding="utf-8") == '{"editado": "a mano"}'
    assert not p["kg"].with_name("kg.pkl.bak").exists()                       # primera vez: nada que copiar
    step_build_kg(mcfg, voice_cards=False)
    assert p["kg"].with_name("kg.pkl.bak").exists()                           # la segunda guarda el grafo anterior
    step_build_kg(mcfg)                                                       # completo: regenera fichas y copia la anterior
    assert p["voice_cards"].with_name("voice_cards.json.bak").read_text(encoding="utf-8") == '{"editado": "a mano"}'
