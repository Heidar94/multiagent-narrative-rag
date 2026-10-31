import json

import pandas as pd
import pytest

from src.agents.graph import build_pipeline, run_scenario
from src.agents.planificador import validate_plan
from src.agents.script_format import parse_script
from src.agents.state import Deps
from src.baselines.llm_only import run_llm_only
from src.baselines.rag_only import run_rag_only
from src.data.chunker import build_chunks
from src.eval import stats
from src.eval.judge import ALL_ITEMS, Judge
from src.llm.fake import FakeLLM
from src.retrieval.embedder import HashEmbedder
from src.retrieval.index import MemoryIndex, build_index
from src.retrieval.search import Retriever

SCENARIO = {"id": "t1", "capitulo_corte": 7, "personajes": ["Monkey D. Luffy"],
            "premisa": "Luffy y Ace se reencuentran en el muelle."}

BAD_PLAN = {"titulo": "Reencuentro", "beats": [
    {"id": 1, "resumen": "Luffy y Ace charlan", "ubicacion": "Muelle", "linea_temporal": "presente",
     "personajes": ["Monkey D. Luffy", "Portgas D. Ace"], "afirmaciones": [{"personaje": "Nami", "organizacion": "Whitebeard Pirates"}],
     "vinetas": ["Luffy corre"]},
    {"id": 2, "resumen": "Gag", "ubicacion": "Muelle", "linea_temporal": "presente", "personajes": ["Nami"], "vinetas": []},
    {"id": 3, "resumen": "Gancho", "ubicacion": "Mar", "linea_temporal": "presente", "personajes": ["Yamato"], "vinetas": []}]}
GOOD_PLAN = {"titulo": "Recuerdo", "beats": [
    {"id": 1, "resumen": "Luffy recuerda a Ace", "ubicacion": "Muelle", "linea_temporal": "flashback",
     "personajes": ["Monkey D. Luffy", "Portgas D. Ace"], "afirmaciones": [{"personaje": "Nami", "organizacion": "Straw Hat Pirates"}],
     "vinetas": ["Luffy corre"]},
    {"id": 2, "resumen": "Gag", "ubicacion": "Muelle", "linea_temporal": "presente", "personajes": ["Nami"], "vinetas": []},
    {"id": 3, "resumen": "Gancho", "ubicacion": "Mar", "linea_temporal": "presente", "personajes": ["Monkey D. Luffy"], "vinetas": []}]}

BAD_SCRIPT = ('# Cap\n\n## Escena 1 — Muelle [PRESENTE]\n**Viñeta 1** · plano general\nDescripción: x\n'
              '- LUFFY: "¡Ace!"\n- ACE: "Hola."\n- SFX: ¡BOOM!\n')
GOOD_SCRIPT = ('# Cap\n\n## Escena 1 — Recuerdo [FLASHBACK]\n**Viñeta 1** · plano general\nDescripción: x\n'
               '- ACE: "Cuídate."\n\n## Escena 2 — Muelle [PRESENTE]\n**Viñeta 1** · plano medio\nDescripción: y\n'
               '- LUFFY: "Lo haré."\n- SFX: ¡DOKI!\n')
STYLE_OK = {"items": {k: True for k in ["formato_guion", "alivio_comico", "dialogos_breves", "onomatopeyas",
                                         "voces_distintas", "gancho_final", "espanol_correcto"]}, "sugerencias": []}


def responder(messages):
    sys_, user = messages[0]["content"], messages[-1]["content"]
    if "Archivista" in sys_:
        return "Listo."
    if "Planificador" in user[:60]:
        return json.dumps(GOOD_PLAN if "CORRECCIONES OBLIGATORIAS" in user else BAD_PLAN)
    if "Guionista" in sys_:
        return GOOD_SCRIPT if "CORRECCIONES QUE DEBES" in user else BAD_SCRIPT
    if "revisor de continuidad" in user[:80]:
        return json.dumps({"contradicciones": []})
    if "revisor de voz" in user[:80]:
        return json.dumps(STYLE_OK)
    if "Extrae las afirmaciones" in user:
        return json.dumps({"afirmaciones": ["Ace es hermano de Luffy.", "Nami pertenece a Whitebeard."]})
    if "verificador de hechos" in user[:60]:
        return json.dumps({"veredicto": "CONTRADICHA" if "Whitebeard" in user.split("## AFIRMACIÓN")[1][:60] else "APOYADA", "razon": "x"})
    if "evaluador de guiones" in user[:60]:
        return json.dumps({k: True for k in ALL_ITEMS})
    return "{}"


@pytest.fixture()
def deps(articles, kg, cfg):
    chunks = list(build_chunks(articles, ["appearance", "personality"], ["personality"], 60))
    emb = HashEmbedder()
    idx = MemoryIndex()
    build_index(idx, chunks, emb)
    summaries = {5: {"title": "Fire Fist", "arc": "Test Arc", "short": "Ace debuts."},
                 6: {"title": "Last Day", "arc": "Test Arc", "short": "Ace leaves."}}
    return Deps(llm=FakeLLM(responder), kg=kg, retriever=Retriever(idx, emb), cfg=cfg, summaries=summaries,
                voice_cards={"Monkey D. Luffy": {"name": "Monkey D. Luffy", "personality": "Carefree.", "speech_cues": ["He laughs Shishishi."]}})


def test_validate_plan():
    assert validate_plan(GOOD_PLAN)["beats"][0]["linea_temporal"] == "flashback"
    with pytest.raises(ValueError, match="beats"):
        validate_plan({"beats": []})
    with pytest.raises(ValueError, match="linea_temporal"):
        validate_plan({"beats": [{"resumen": "a", "linea_temporal": "futuro"}] * 3})


def test_parse_script_scenes():
    scenes = parse_script(GOOD_SCRIPT)
    assert [(s.number, s.flashback) for s in scenes] == [(1, True), (2, False)]
    assert scenes[0].speakers == ["ACE"] and scenes[1].lines[-1][0] == "SFX"


def test_full_pipeline_corrects_plan_and_script(deps):
    pipe = build_pipeline(deps, use_langgraph=False)  # ejecutor propio (langgraph no es obligatorio)
    res = run_scenario(deps, SCENARIO, pipe)
    rep = res["report"]
    assert rep["plan_revisions"] == 1        # el plan malo se rehízo una vez
    assert res["plan"]["titulo"] == "Recuerdo"
    assert rep["review"]["approved"] is True
    assert rep["script_revisions"] == 1      # el guion malo se reescribió una vez
    assert "ACE" in res["script"] and "[FLASHBACK]" in res["script"]
    steps = [h["step"] for h in rep["history"]]
    assert steps == ["verificador_plan", "verificador_plan", "guionista", "revisor", "guionista", "revisor"]
    msgs = " ".join(rep["history"][0]["issues"])
    assert "Portgas D. Ace está muerto" in msgs and "Yamato no debuta" in msgs and "no pertenece" in msgs
    assert res["metrics"]["calls"] >= 8 and "Monkey D. Luffy" in rep["entities"]


def test_pipeline_gives_up_after_max_revisions(deps):
    import copy

    deps.cfg = copy.deepcopy(deps.cfg)
    deps.cfg["agents"].update(max_plan_revisions=1, max_script_revisions=2)  # independiente de config.yaml
    deps.llm = FakeLLM(lambda m: BAD_PLAN_JSON if "Planificador" in m[-1]["content"][:60]
                       else responder(m) if "Guionista" not in m[0]["content"] else BAD_SCRIPT)
    pipe = build_pipeline(deps, use_langgraph=False)
    res = run_scenario(deps, SCENARIO, pipe)
    assert res["report"]["plan_revisions"] == 2           # 1 vuelta permitida, luego sigue con errores
    assert res["report"]["script_revisions"] == 3         # guion inicial + 2 reescrituras, siempre rechazado
    assert res["report"]["review"]["approved"] is False and res["script"]


BAD_PLAN_JSON = json.dumps(BAD_PLAN)


def test_baselines(deps):
    s0 = run_llm_only(deps, SCENARIO)
    s1 = run_rag_only(deps, SCENARIO)
    assert s0["system"] == "S0" and s1["system"] == "S1" and s1["report"]["retrieved"]
    user_s1 = deps.llm.calls[-1][-1]["content"]
    assert "Fragmentos del canon" in user_s1
    assert "sin contexto" in deps.llm.calls[0][-1]["content"]


def test_judge_scores(deps):
    judge = Judge(deps, "fake")
    res = {"scenario_id": "t1", "system": "S0", "script": BAD_SCRIPT, "metrics": {"wall_seconds": 3}}
    sc = judge.score(res, SCENARIO, "cfg")
    assert sc["n_claims"] == 2 and sc["n_contradicted"] == 1 and sc["contradiction_rate"] == 0.5
    assert sc["temporal_violations"] == 1 and sc["consistency_score"] == 1.0 and sc["words"] > 5


def test_generate_resumes(tmp_path, deps, cfg):
    from src.pipeline import generate

    cfg2 = json.loads(json.dumps(cfg))
    cfg2["paths"]["results"] = str(tmp_path)
    out = generate(cfg2, "r1", ["S0", "S1"], "qwen", "memory", [SCENARIO], deps=deps)
    n_calls = len(deps.llm.calls)
    generate(cfg2, "r1", ["S0", "S1"], "qwen", "memory", [SCENARIO], deps=deps)
    assert len(deps.llm.calls) == n_calls  # nada se regenera
    rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
    assert [r["system"] for r in rows] == ["S0", "S1"] and rows[0]["config"] == "qwen-memory"


def test_stats():
    assert stats.holm_correction([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert stats.cohen_kappa([1, 1, 0, 0], [1, 1, 0, 0]) == 1.0
    assert stats.cohen_kappa([1, 0, 1, 0], [0, 1, 0, 1]) == -1.0
    assert stats.cohen_kappa([1, 1, 0, 0], [1, 0, 0, 0]) == pytest.approx(0.5)
    rows = []
    for i in range(12):
        rows += [{"scenario_id": f"s{i}", "system": "S0", "m": 0.5 + 0.01 * i},
                 {"scenario_id": f"s{i}", "system": "S1", "m": 0.35 + 0.01 * i},
                 {"scenario_id": f"s{i}", "system": "S2", "m": 0.1 + 0.005 * i}]
    rep = stats.analyze(pd.DataFrame(rows), ["m"])["m"]
    assert rep["friedman"]["p"] < 0.001 and rep["friedman"]["n"] == 12
    assert all(r["significant_0.05"] for r in rep["pairwise"]) and rep["pairwise"][0]["r"] > 0.8


def _revisor_llm(style_items, contradictions=()):
    def fn(messages):
        user = messages[-1]["content"]
        if "revisor de continuidad" in user[:80]:
            return json.dumps({"contradicciones": list(contradictions)})
        return json.dumps({"items": style_items, "sugerencias": ["x"]})
    return FakeLLM(fn)


def test_plan_characters_enter_dossier_with_immutable_facts(deps):
    from src.agents.planificador import run_verificador_plan
    from src.agents.state import dossier_to_text

    state = {"chapter_cut": 7, "plan": validate_plan(GOOD_PLAN), "dossier": {"entities": []}, "history": []}
    out = run_verificador_plan(state, deps)
    names = [e["name"] for e in out["dossier"]["entities"]]
    assert "Portgas D. Ace" in names and "Monkey D. Luffy" in names
    text = dossier_to_text(out["dossier"])
    assert "HECHOS INMUTABLES" in text and "Portgas D. Ace ha muerto" in text


def test_revisor_non_blocking_style_does_not_force_rewrite(deps):
    from src.agents.revisor import run_revisor

    items = {**STYLE_OK["items"], "alivio_comico": False, "voces_distintas": False, "dialogos_breves": False}
    deps.llm = _revisor_llm(items)
    out = run_revisor({"chapter_cut": 7, "script": GOOD_SCRIPT, "dossier": {"entities": []}}, deps)
    assert out["review"]["approved"] is True and out["script_revisions"] == 0
    assert set(out["review"]["style_failed"]) == {"alivio_comico", "voces_distintas", "dialogos_breves"}


def test_revisor_blocking_style_and_contradiction_correction(deps):
    from src.agents.revisor import run_revisor

    items = {**STYLE_OK["items"], "espanol_correcto": False}
    contra = [{"cita": "Luffy salvó a Ace", "motivo": "Ace murió", "correccion": "Luffy no llega a tiempo", "severidad": "alta"}]
    deps.llm = _revisor_llm(items, contra)
    out = run_revisor({"chapter_cut": 7, "script": GOOD_SCRIPT, "dossier": {"entities": []}}, deps)
    assert out["review"]["approved"] is False
    assert any("Cámbialo así: Luffy no llega a tiempo" in i["message"] for i in out["review"]["issues"])


def test_revisor_keeps_best_script(deps):
    from src.agents.revisor import run_revisor

    deps.llm = _revisor_llm(STYLE_OK["items"])
    base = {"chapter_cut": 7, "dossier": {"entities": []}}
    # una versión peor (Ace habla en presente) no desplaza a la mejor ya vista
    worse = run_revisor({**base, "script": BAD_SCRIPT, "best_script": "MEJOR", "best_score": [0, 0]}, deps)
    assert worse["best_script"] == "MEJOR"
    first = run_revisor({**base, "script": BAD_SCRIPT}, deps)
    better = run_revisor({**base, "script": GOOD_SCRIPT, "best_script": first["best_script"],
                          "best_score": first["best_score"]}, deps)
    assert better["best_script"] == GOOD_SCRIPT and better["best_score"][0] < first["best_score"][0]


def test_pipeline_returns_best_script_when_never_approved(deps):
    deps.llm = FakeLLM(lambda m: BAD_PLAN_JSON if "Planificador" in m[-1]["content"][:60]
                       else responder(m) if "Guionista" not in m[0]["content"] else BAD_SCRIPT)
    res = run_scenario(deps, SCENARIO, build_pipeline(deps, use_langgraph=False))
    assert res["report"]["review"]["approved"] is False
    assert res["script"] == BAD_SCRIPT and res["report"]["best_score"][0] >= 1


def test_revisor_only_high_severity_contradictions_block(deps):
    from src.agents.revisor import run_revisor

    contra = [{"cita": "A", "motivo": "m1", "correccion": "c1", "severidad": "media"},
              {"cita": "B", "motivo": "m2", "correccion": "c2", "severidad": "baja"}]
    deps.llm = _revisor_llm(STYLE_OK["items"], contra)
    out = run_revisor({"chapter_cut": 7, "script": GOOD_SCRIPT, "dossier": {"entities": []}}, deps)
    assert out["review"]["approved"] is True
    assert any("«A»" in s for s in out["review"]["suggestions"]) and not any("«B»" in s for s in out["review"]["suggestions"])


def test_validate_scenarios(kg):
    from src.eval.scenarios import validate_scenario

    ok = {"id": "a", "capitulo_corte": 5, "personajes": ["Luffy", "Ace"], "premisa": "x"}
    assert validate_scenario(ok, kg) == []
    bad = {"id": "b", "capitulo_corte": 6, "personajes": ["Ace", "Yamato", "Fulano"], "premisa": "x"}
    msgs = " | ".join(validate_scenario(bad, kg))
    assert "Ace está muerto" in msgs and "Yamato aún no ha debutado" in msgs and "Fulano" in msgs
    assert validate_scenario({**bad, "permitidos_muertos": ["Ace"]}, kg) != []
    assert "no existe" in validate_scenario({**ok, "capitulo_corte": 999}, kg)[0]


def test_role_models_split_calls_and_sum_usage(deps):
    guion, revi = FakeLLM(responder), FakeLLM(responder)
    deps.role_llms = {"guionista": guion, "revisor": revi}
    res = run_scenario(deps, SCENARIO, build_pipeline(deps, use_langgraph=False))
    assert res["report"]["review"]["approved"] is True
    assert deps.llm.calls and guion.calls and revi.calls          # cada agente usó su propio cliente
    assert all("revisor de" not in c[0]["content"][:80] for c in guion.calls)
    total = len(deps.llm.calls) + len(guion.calls) + len(revi.calls)
    assert res["metrics"]["calls"] == total                       # el coste suma todos los modelos


def test_role_profiles_label_and_validation(cfg):
    from src.pipeline import config_label, resolve_role_profiles

    base = cfg["llm"]["generator"]
    assert config_label(cfg, "qwen", "chroma") == "qwen-chroma"
    assert config_label(cfg, "qwen", "chroma", {"revisor": "gemma26", "guionista": "gemma26"}) == \
        "qwen+guionista-gemma26+revisor-gemma26-chroma"
    assert resolve_role_profiles(cfg, "qwen", {"guionista": "qwen"}) == {}   # igual al general: sin mezcla
    with pytest.raises(ValueError, match="Agente desconocido"):
        resolve_role_profiles(cfg, base, {"critico": "qwen"})


def test_interactive_menu_systems_and_roles(cfg):
    from src.cli_menu import interactive_generate

    def run(answers):
        it = iter(answers)
        return interactive_generate(cfg, [{"id": "a"}, {"id": "b"}], read=lambda _p: next(it), out=lambda *_: None)

    # S0 solo, perfil por defecto, todos los escenarios, backend/nombre por defecto, confirmar
    p = run(["1", "", "", "", "run_x", ""])
    assert p["systems"] == ["S0"] and p["scenarios"] is None and p["run"] == "run_x" and p["role_profiles"] == {}
    # todos los sistemas + otro modelo para el guionista + escenarios 2
    p = run(["4", "qwen", "s", "", "", "gemma26", "", "2", "2", "", "run_y", "s"])
    assert p["systems"] == ["S0", "S1", "S2"] and p["role_profiles"] == {"guionista": "gemma26"}
    assert p["scenarios"] == ["b"]
    # cancelar al confirmar
    assert run(["3", "", "n", "", "", "", "n"]) is None
