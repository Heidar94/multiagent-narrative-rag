"""Menú principal de ``python main.py``: todas las tareas del proyecto sin recordar los comandos.

Cada acción reúne los parámetros por pantalla, comprueba lo que necesita (corpus, grafo, índice, LM Studio) y llama al
mismo ``cmd_*`` que usa la línea de comandos (se reciben en ``commands``), así que menú y CLI hacen exactamente lo mismo.
Un error en una acción se muestra y vuelve al menú; nunca lo cierra.
"""
from __future__ import annotations

import csv
import re
from argparse import Namespace
from datetime import datetime
from pathlib import Path
from typing import Callable

from .cli_menu import _ask, _pick_many, choose_scenarios
from .config import path_of

YES = ("s", "si", "sí", "y", "yes")


# --------------------------------------------------------------------------- estado del proyecto
def _natural(name: str) -> list:
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


def list_runs(cfg: dict) -> list[dict]:
    """Ejecuciones de ``results/`` (carpetas con historias, puntuaciones o anotaciones), en orden natural."""
    base = path_of(cfg, "results")
    if not base.exists():
        return []
    runs = []
    for d in sorted((p for p in base.iterdir() if p.is_dir()), key=lambda p: _natural(p.name)):
        gen, scores = sorted(d.glob("gen_*.jsonl")), sorted(d.glob("scores_*.jsonl"))
        if gen or scores or (d / "annotation").is_dir():
            runs.append({"name": d.name, "gen": gen, "scores": scores,
                         "calibration": (d / "blind_key.csv").exists()})
    return runs


def lm_studio_status(cfg: dict, timeout: float = 3.0) -> tuple[bool, str]:
    import requests

    try:
        r = requests.get(cfg["llm"]["base_url"].rstrip("/") + "/models", timeout=timeout,
                         headers={"Authorization": f"Bearer {cfg['llm'].get('api_key', 'lm-studio')}"})
        return True, f"{len(r.json().get('data', []))} modelos"
    except Exception:  # noqa: BLE001 - cualquier fallo de red = servidor no disponible
        return False, "sin conexión"


def project_status(cfg: dict) -> dict:
    p = lambda k: path_of(cfg, k)  # noqa: E731
    index_dir = p("index_dir")
    kg = p("kg")
    return {
        "xml": p("xml").exists(), "corpus": p("articles").exists(),
        "eda_inputs": p("summary").exists() and p("metadata_csv").exists(),
        "kg": kg.exists(), "kg_date": datetime.fromtimestamp(kg.stat().st_mtime) if kg.exists() else None,
        "voice_cards": p("voice_cards").exists(), "chunks": p("chunks").exists(),
        "index": index_dir.exists() and any(index_dir.iterdir()),
        "runs": len(list_runs(cfg)),
    }


# --------------------------------------------------------------------------- contexto y utilidades
class Menu:
    def __init__(self, cfg: dict, commands: dict[str, Callable], read: Callable[[str], str] = input,
                 out: Callable[[str], None] = print, lm_check: Callable[[dict], tuple[bool, str]] | None = None):
        self.cfg, self.commands, self.read, self.out = cfg, commands, read, out
        self.lm_check = lm_check or lm_studio_status

    # entrada
    def ask(self, prompt: str, default: str = "") -> str:
        return _ask(prompt, default, self.read)

    def yes(self, prompt: str, default: bool = True) -> bool:
        ans = self.ask(f"{prompt} ({'S/n' if default else 's/N'})", "s" if default else "n")
        return ans.lower() in YES

    def option(self, title: str, options: list[str], back: str = "Volver") -> int:
        """Muestra una lista numerada y devuelve el número elegido (0 = volver)."""
        self.out(f"\n{title}")
        for i, o in enumerate(options, 1):
            self.out(f"  {i}) {o}")
        self.out(f"  0) {back}")
        while True:
            ans = self.ask("Opción", "0")
            if ans.isdigit() and 0 <= int(ans) <= len(options):
                return int(ans)
            self.out("  Opción no válida.")

    def pick(self, labels: list[str], prompt: str, multi: bool = True, default: str = "") -> list[int]:
        """Elige uno o varios elementos de una lista (``1,3`` o ``2-4``); devuelve índices base 0, ``[]`` si se cancela."""
        for i, label in enumerate(labels, 1):
            self.out(f"  {i}) {label}")
        while True:
            ans = self.ask(f"{prompt} (0 = cancelar)" + (" (varios: 1,3 o 2-4)" if multi else ""), default)
            if ans in ("0", ""):
                return []
            chosen = _pick_many([str(i) for i in range(1, len(labels) + 1)], ans)
            if chosen and (multi or len(chosen) == 1):
                return [int(c) - 1 for c in chosen]
            self.out("  Selección no válida.")

    def choose_profile(self, title: str, default: str) -> str:
        names = list(self.cfg["llm"]["profiles"])
        self.out(f"\n{title}")
        for i, n in enumerate(names, 1):
            self.out(f"  {i}) {n}  ({self.cfg['llm']['profiles'][n]['model']}){'  <- por defecto' if n == default else ''}")
        while True:
            ans = self.ask("Número o nombre del perfil", default)
            if ans in names:
                return ans
            if ans.isdigit() and 1 <= int(ans) <= len(names):
                return names[int(ans) - 1]
            self.out("  Perfil no válido.")

    # comprobaciones previas
    def need(self, *what: str) -> bool:
        """Comprueba lo necesario; avisa de qué falta y cómo crearlo. ``False`` si no se puede seguir."""
        st = project_status(self.cfg)
        missing = {
            "corpus": (not st["corpus"], "falta el corpus limpio: Datos y grafo > Extraer y limpiar el corpus"),
            "kg": (not st["kg"], "falta el grafo de conocimiento: Datos y grafo > Grafo de conocimiento"),
            "index": (not st["index"], "falta el índice vectorial: Datos y grafo > Índice vectorial"),
        }
        ok = True
        for w in what:
            if w in missing and missing[w][0]:
                self.out(f"  ⚠ {missing[w][1]}.")
                ok = False
        if "lm" in what and ok:
            up, _ = self.lm_check(self.cfg)
            if not up:
                self.out("  ⚠ LM Studio no responde (arranca el servidor local y carga un modelo).")
                ok = self.yes("¿Continuar de todos modos?", False)
        return ok

    def run(self, name: str, **kw) -> bool:
        """Ejecuta ``cmd_<name>``; muestra los errores en vez de cerrar el menú."""
        defaults = {"interactive": False, "run": None, "gen": None, "judge": None, "backend": None, "scenarios": None,
                    "systems": None, "profile": None, "limit": None, "role_model": None, "blind": False, "out": None,
                    "seed": 42, "key": None, "annotations": None, "runs": None, "xml": None, "max_pages": None,
                    "rechunk": False, "copy_from": None, "profiles": None, "no_voice_cards": False,
                    "no_chunks": False, "force": False}
        args = Namespace(**{**defaults, **kw})
        try:
            self.commands[name](args, self.cfg)
            return True
        except SystemExit as e:
            if isinstance(e.code, str):
                self.out(f"  ⚠ {e.code}")
            elif e.code:
                self.out("  ⚠ La acción terminó con errores o avisos (revisa lo que se ha mostrado arriba).")
            return not e.code
        except KeyboardInterrupt:
            self.out("\n  Cancelado.")
        except Exception as e:  # noqa: BLE001
            self.out(f"  ⚠ Error: {type(e).__name__}: {e}")
        return False

    # selección de ejecuciones
    def choose_runs(self, need: str, multi: bool = True, prompt: str = "Ejecuciones") -> list[dict]:
        runs = [r for r in list_runs(self.cfg) if r[need]] if need in ("gen", "scores") else list_runs(self.cfg)
        if not runs:
            self.out(f"  No hay ejecuciones con {'historias' if need == 'gen' else 'puntuaciones'} en results/.")
            return []
        self.out("")
        labels = [f"{r['name']:<24} historias: {len(r['gen'])} archivo(s) · puntuaciones: {len(r['scores'])}" for r in runs]
        return [runs[i] for i in self.pick(labels, prompt, multi)]


# --------------------------------------------------------------------------- acciones
def action_generate(m: Menu) -> None:
    if m.need("kg", "index", "lm"):
        m.run("generate", interactive=True)


def action_evaluate(m: Menu) -> None:
    if not m.need("kg", "index", "lm"):
        return
    runs = m.choose_runs("gen", multi=False, prompt="Ejecución a evaluar")
    if not runs:
        return
    files = runs[0]["gen"]
    m.out("\nConfiguraciones de esa ejecución:")
    picked = m.pick([f.name for f in files], "Archivos a evaluar", True, "1" if len(files) == 1 else "")
    if not picked:
        return
    judge = m.choose_profile("Modelo juez (mejor distinto de los generadores):", m.cfg["llm"]["judge"])
    backend = m.ask("Base vectorial (memory/chroma/qdrant)", m.cfg["retrieval"]["backend"])
    for i in picked:
        m.run("evaluate", gen=str(files[i]), judge=judge, backend=backend)


def action_stats(m: Menu) -> None:
    runs = m.choose_runs("scores", multi=True, prompt="Ejecuciones a comparar")
    if not runs:
        return
    from .eval.report import load_scores

    judges = sorted({r["judge"] for r in load_scores(path_of(m.cfg, "results"), [r["name"] for r in runs])})
    judge = None
    if len(judges) > 1:
        m.out("\nHay puntuaciones de varios jueces:")
        sel = m.pick(["todos juntos (no recomendado)"] + judges, "Juez", False, "2")
        if not sel:
            return
        judge = None if sel[0] == 0 else judges[sel[0] - 1]
    m.run("stats", run=[r["name"] for r in runs], judge=judge)


def action_export_md(m: Menu) -> None:
    runs = m.choose_runs("gen", multi=True, prompt="Ejecuciones a exportar a Markdown")
    if runs:
        m.run("export", run=[r["name"] for r in runs])


def _annotation_progress(calib: Path) -> tuple[int, int]:
    """(textos con alguna anotación, textos totales) de una carpeta de calibración."""
    files = sorted((calib / "annotation").glob("T*.csv"))
    done = 0
    for f in files:
        with open(f, encoding="utf-8-sig", newline="") as fh:
            done += any((r.get("humano") or "").strip() for r in csv.DictReader(fh))
    return done, len(files)


def action_calibration(m: Menu) -> None:
    while True:
        o = m.option("Calibración humana del juez", ["Crear textos anonimizados y plantillas de anotación",
                                                     "Calcular el acuerdo humano ↔ juez (kappa)"])
        if o == 0:
            return
        results = path_of(m.cfg, "results")
        if o == 1:
            runs = m.choose_runs("gen", multi=True, prompt="Ejecuciones de las que sacar los textos")
            if not runs:
                continue
            from .eval.blind import has_annotations

            name = m.ask("Nombre de la carpeta (dentro de results/)", "calibracion")
            if has_annotations(results / name):
                m.out(f"  ⚠ results/{name} ya tiene anotaciones rellenadas: elige otro nombre.")
                continue
            seed = m.ask("Semilla del orden aleatorio", "42")
            only_scen = only_sys = None
            if not m.yes("¿Usar todas las historias de esas ejecuciones?", True):
                from .pipeline import load_scenarios

                only_scen = choose_scenarios([s["id"] for s in load_scenarios(m.cfg)], m.read, m.out)
                sys_ans = m.ask("Sistemas (S0 S1 S2; vacío = todos)", "")
                only_sys = [s for s in sys_ans.upper().replace(",", " ").split() if s in ("S0", "S1", "S2")] or None
            if m.run("export", run=[r["name"] for r in runs], blind=True, out=name, seed=int(seed) if seed.isdigit() else 42,
                     scenarios=only_scen, systems=only_sys):
                m.out(f"\n  Anota los textos de results/{name}/blind con las plantillas de results/{name}/annotation "
                      f"(instrucciones en LEEME.md). No abras blind_key.csv hasta terminar.")
        else:
            calibs = [r for r in list_runs(m.cfg) if r["calibration"]]
            if not calibs:
                m.out("  No hay carpetas de calibración: crea una primero (opción 1).")
                continue
            m.out("\nCarpetas de calibración:")
            labels = []
            for c in calibs:
                done, total = _annotation_progress(results / c["name"])
                labels.append(f"{c['name']:<24} textos anotados: {done}/{total}")
            sel = m.pick(labels, "Carpeta", False, "1" if len(calibs) == 1 else "")
            if not sel:
                continue
            calib = calibs[sel[0]]["name"]
            done, _ = _annotation_progress(results / calib)
            if done == 0:
                m.out("  ⚠ Aún no hay ninguna anotación rellenada en esa carpeta.")
                continue
            from .eval.agreement import runs_from_key
            from .eval.report import load_scores

            runs = runs_from_key(results / calib / "blind_key.csv")
            judges = sorted({r["judge"] for r in load_scores(results, runs)})
            judge = None
            if len(judges) > 1:
                sel = m.pick(["todos los jueces"] + judges, "Juez", False, "1")
                if not sel:
                    continue
                judge = None if sel[0] == 0 else judges[sel[0] - 1]
            m.run("agreement", annotations=str(results / calib / "annotation"), runs=None, judge=judge)


def action_eda(m: Menu) -> None:
    if not project_status(m.cfg)["eda_inputs"]:
        m.out("  ⚠ El EDA necesita el resumen y los metadatos que crea la extracción del corpus.")
        if not (project_status(m.cfg)["xml"] and m.yes("¿Extraer ahora el corpus (≈1 min)?", True)):
            return
        if not m.run("ingest"):
            return
    m.run("eda")


def action_graph(m: Menu) -> None:
    st = project_status(m.cfg)
    if not st["corpus"]:
        m.out("  ⚠ Falta el corpus limpio (data/onepiece_clean.jsonl).")
        if not (st["xml"] and m.yes("¿Extraerlo ahora (≈1 min)?", True)) or not m.run("ingest"):
            return
        st = project_status(m.cfg)
    m.out("\nGrafo de conocimiento: " + (f"existe (actualizado el {st['kg_date']:%d/%m/%Y %H:%M})" if st["kg"]
                                       else "todavía no existe") + ".")
    o = m.option("¿Qué quieres reconstruir?", [
        "Solo el grafo y los resúmenes de capítulo (rápido; conserva fichas de voz y chunks)",
        "Todo: grafo, resúmenes, fichas de voz y chunks (las fichas de voz se regeneran y sobrescriben tus ediciones a mano)"])
    if o == 0:
        return
    full = o == 2
    if full and not m.yes("Se sobrescribirán las fichas de voz (queda una copia .bak). ¿Continuar?", False):
        return
    if m.run("build_kg", no_voice_cards=not full, no_chunks=not full):
        m.out("  Listo (el grafo anterior queda en data/kg.pkl.bak)."
              + (" Si cambió el corpus, reconstruye también el índice vectorial." if full else ""))


def action_ingest(m: Menu) -> None:
    if not project_status(m.cfg)["xml"]:
        m.out(f"  ⚠ No encuentro el volcado XML ({path_of(m.cfg, 'xml')}).")
        return
    m.out("\nLa extracción lee el XML de la wiki (≈1 min) y SOBRESCRIBE el corpus, los alias y los metadatos.")
    n = m.ask("Número de páginas para una prueba rápida (vacío = todas)", "")
    if m.yes("¿Continuar?", True):
        m.run("ingest", max_pages=int(n) if n.isdigit() else None)
        m.out("  Después: reconstruye el grafo y el índice vectorial.")


def action_index(m: Menu) -> None:
    st = project_status(m.cfg)
    if not st["corpus"]:
        m.out("  ⚠ Falta el corpus limpio: extráelo primero.")
        return
    if m.lm_check(m.cfg)[0]:
        m.out("  ⚠ LM Studio está activo y ocupa VRAM: BGE-M3 indexa mejor en GPU con LM Studio parado "
              "(o usa retrieval.device: cpu en config.yaml).")
    m.out("\nIndexar calcula los embeddings de todos los chunks con BGE-M3 (≈4 min en GPU).")
    backend = m.ask("Base vectorial (memory/chroma/qdrant)", m.cfg["retrieval"]["backend"])
    rechunk = m.yes("¿Volver a trocear el corpus antes (si cambió)?", not st["chunks"])
    if m.yes("¿Continuar?", True):
        m.run("index", backend=backend, rechunk=rechunk)


def action_models(m: Menu) -> None:
    if m.need("lm"):
        m.run("models")


def action_pilot(m: Menu) -> None:
    if not m.need("lm"):
        return
    names = list(m.cfg["llm"]["profiles"])
    m.out("\nPerfiles a probar (plan JSON con 5 premisas):")
    sel = m.pick(names, "Perfiles", True, "")
    if sel and m.yes("Cada modelo se carga en LM Studio; puede tardar varios minutos. ¿Continuar?", True):
        m.run("pilot", profiles=[names[i] for i in sel])


# --------------------------------------------------------------------------- menú principal
def _status_line(m: Menu) -> str:
    st = project_status(m.cfg)
    up, info = m.lm_check(m.cfg)
    ok = lambda b: "✔" if b else "✘"  # noqa: E731
    return (f"corpus {ok(st['corpus'])} · grafo {ok(st['kg'])}" + (f" ({st['kg_date']:%d/%m %H:%M})" if st["kg"] else "")
            + f" · índice {ok(st['index'])} · LM Studio {ok(up)} ({info}) · ejecuciones: {st['runs']}")


def run_main_menu(cfg: dict, commands: dict[str, Callable], read: Callable[[str], str] = input,
                  out: Callable[[str], None] = print, lm_check: Callable[[dict], tuple[bool, str]] | None = None) -> None:
    m = Menu(cfg, commands, read, out, lm_check)
    sections = [
        ("Generar historias (S0 / S1 / S2)", action_generate),
        ("Evaluar historias con un juez", action_evaluate),
        ("Resultados: estadística y tablas por escenario", action_stats),
        ("Exportar historias a Markdown legible", action_export_md),
        ("Calibración humana del juez (textos ciegos, kappa)", action_calibration),
        ("Datos y grafo de conocimiento (EDA, grafo, corpus, índice, escenarios)", None),
        ("LM Studio y modelos (listar modelos, piloto)", None),
    ]
    try:
        while True:
            out("\n=== TFM · Sistema multi-agente + RAG (One Piece) ===")
            out(_status_line(m))
            o = m.option("¿Qué quieres hacer?", [s[0] for s in sections], back="Salir")
            if o == 0:
                return
            if o == 6:
                _data_menu(m)
            elif o == 7:
                _models_menu(m)
            else:
                sections[o - 1][1](m)
    except (EOFError, KeyboardInterrupt):
        out("\nHasta luego.")


def _data_menu(m: Menu) -> None:
    actions = [("Análisis exploratorio (EDA)", action_eda), ("Grafo de conocimiento (crear o actualizar)", action_graph),
               ("Extraer y limpiar el corpus (XML → JSONL)", action_ingest), ("Índice vectorial (BGE-M3)", action_index),
               ("Validar los escenarios contra el grafo", lambda mm: mm.need("kg") and mm.run("validate_scenarios"))]
    while True:
        o = m.option("Datos y grafo de conocimiento", [a[0] for a in actions])
        if o == 0:
            return
        actions[o - 1][1](m)


def _models_menu(m: Menu) -> None:
    actions = [("Modelos disponibles en LM Studio", action_models), ("Piloto de JSON con varios modelos", action_pilot)]
    while True:
        o = m.option("LM Studio y modelos", [a[0] for a in actions])
        if o == 0:
            return
        actions[o - 1][1](m)
