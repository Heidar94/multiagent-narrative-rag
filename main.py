"""
CLI del proyecto: Sistema multi-agente y RAG para la continuidad narrativa (One Piece).

    python main.py ingest [--max_pages N]     extracción v2 + limpieza (XML -> JSONL)
    python main.py eda                        análisis exploratorio
    python main.py build-kg [--no-voice-cards] [--no-chunks]   grafo NetworkX + resúmenes + fichas de voz + chunks (sin LLM)
    python main.py index [--backend chroma]   chunking + embeddings + índice vectorial
    python main.py models                     modelos disponibles en LM Studio
    python main.py pilot --profiles qwen gemma   prueba piloto de modelos
    python main.py                            MENÚ PRINCIPAL: generar, evaluar, resultados, calibración, EDA, grafo, índice...
    python main.py menu                       lo mismo, explícito
    python main.py generate -i                solo el menú de generación (sistemas S0/S1/S2/todos, modelos, escenarios)
    python main.py generate --run r1 --systems S0 S1 S2 [--profile qwen] [--backend chroma]
                  [--role-model guionista=gemma26 --role-model revisor=gemma26]   (modelo propio por agente de S2)
    python main.py evaluate --gen results/r1/gen_qwen-chroma.jsonl [--judge gemma]
    python main.py export --run r1            exporta las historias de una ejecución a Markdown (results/r1/md/)
    python main.py export --blind --run r1 r2 --out calibracion [--seed 42]   textos anonimizados + plantillas de anotación
    python main.py agreement --annotations results/calibracion/annotation --runs r1 r2   kappa humano vs cada juez
    python main.py validate-scenarios         comprueba los escenarios contra el grafo (corte, vivos, debutados)
    python main.py stats --run r1 [r2 ...]    Friedman + Wilcoxon/Holm, tabla por escenario (CSV/MD) y orden con la cota pesimista
"""
import argparse
import json
import sys
from pathlib import Path

from src.config import load_config, path_of


def cmd_ingest(args, cfg):
    from src.data.extractor import extract_and_clean_dataset

    extract_and_clean_dataset(
        xml_path=args.xml or str(path_of(cfg, "xml")),
        output_jsonl=str(path_of(cfg, "articles")),
        output_metadata_csv=str(path_of(cfg, "metadata_csv")),
        redirects_json=str(path_of(cfg, "redirects")),
        summary_json=str(path_of(cfg, "summary")),
        max_pages=args.max_pages,
    )


def cmd_eda(args, cfg):
    from src.eda import run_eda

    run_eda(summary_path=str(path_of(cfg, "summary")), metadata_csv=str(path_of(cfg, "metadata_csv")))


def cmd_build_kg(args, cfg):
    from src.pipeline import step_build_kg, step_chunks

    step_build_kg(cfg, voice_cards=not getattr(args, "no_voice_cards", False))
    if not getattr(args, "no_chunks", False):
        step_chunks(cfg)


def cmd_index(args, cfg):
    from src.pipeline import step_chunks, step_index

    if args.copy_from:
        from src.pipeline import step_copy_index

        step_copy_index(cfg, args.copy_from, args.backend or cfg["retrieval"]["backend"])
        return
    if args.rechunk or not path_of(cfg, "chunks").exists():
        step_chunks(cfg)
    step_index(cfg, args.backend)


def cmd_models(args, cfg):
    from src.config import llm_profile
    from src.llm.client import LLMClient

    client = LLMClient(llm_profile(cfg, args.profile))
    for m in client.list_models():
        print(m)


def cmd_pilot(args, cfg):
    from src.llm.pilot import run_pilot

    run_pilot(cfg, args.profiles, path_of(cfg, "results") / "pilot.csv")


def _parse_role_models(items: list[str] | None) -> dict | None:
    if not items:
        return None
    roles = {}
    for it in items:
        role, sep, prof = it.partition("=")
        if not sep or not prof:
            raise SystemExit(f"--role-model espera AGENTE=PERFIL (recibido {it!r})")
        roles[role.strip()] = prof.strip()
    return roles


def cmd_generate(args, cfg):
    from src.pipeline import generate, load_scenarios

    if args.interactive:
        from src.cli_menu import interactive_generate

        params = interactive_generate(cfg, load_scenarios(cfg))
        if params is None:
            print("Cancelado.")
            return
        scenarios = load_scenarios(cfg, params["scenarios"])
        generate(cfg, params["run"], params["systems"], params["profile"], params["backend"], scenarios,
                 role_profiles=params["role_profiles"])
        return
    if not args.run:
        raise SystemExit("Falta --run NOMBRE (o usa -i / --interactive para el menú)")
    scenarios = load_scenarios(cfg, args.scenarios, args.limit)
    generate(cfg, args.run, args.systems or ["S0", "S1", "S2"], args.profile, args.backend, scenarios,
             role_profiles=_parse_role_models(args.role_model))


def cmd_evaluate(args, cfg):
    from src.pipeline import evaluate

    evaluate(cfg, args.gen, args.judge, args.backend)


def cmd_export(args, cfg):
    from src.pipeline import load_scenarios

    scenarios = {s["id"]: s for s in load_scenarios(cfg)}
    runs = args.run or []
    if args.blind:
        from src.eval.blind import export_blind

        if not runs or not args.out:
            raise SystemExit("--blind necesita --run r1 [r2 ...] y --out NOMBRE")
        try:
            res = export_blind(path_of(cfg, "results"), scenarios, runs, args.out, args.seed,
                               args.scenarios, args.systems, force=getattr(args, "force", False))
        except ValueError as e:
            raise SystemExit(str(e))
        print(f"{res['n']} textos anonimizados en {res['out_dir'] / 'blind'} (instrucciones en LEEME.md; "
              f"la clave está en blind_key.csv: no abrirla hasta terminar de anotar)")
        return
    from src.export import export_file

    if args.gen:
        files = [Path(args.gen)]
    elif runs:
        files = [f for r in runs for f in sorted((path_of(cfg, "results") / r).glob("gen_*.jsonl"))]
    else:
        raise SystemExit("Indica --run NOMBRE (todas sus configuraciones) o --gen archivo.jsonl")
    if not files:
        raise SystemExit("No hay archivos gen_*.jsonl que exportar")
    for f in files:
        paths = export_file(f, scenarios)
        print(f"{f.name}: {len(paths)} historias -> {f.parent / 'md'}")


def cmd_agreement(args, cfg):
    from src.eval.agreement import compute_agreement

    try:
        rep = compute_agreement(path_of(cfg, "results"), Path(args.annotations), args.runs, args.key, args.judge, args.out)
    except FileNotFoundError as e:
        raise SystemExit(f"No encuentro {e.filename}: ¿es la carpeta annotation de una calibración creada con export --blind?")
    out = Path(args.out) if args.out else Path(args.annotations).parent
    texto = (out / "agreement.md").read_text(encoding="utf-8")
    enc = getattr(sys.stdout, "encoding", None) or "utf-8"
    print(texto.encode(enc, errors="replace").decode(enc))  # κ no cabe en la consola cp1252 de Windows
    print(f"Desacuerdos para revisar uno a uno: {out / 'disagreements.csv'} ({len(rep['disagreements'])} filas)")


def cmd_validate_scenarios(args, cfg):
    from src.eval.scenarios import validate_all
    from src.kg.queries import KnowledgeGraph
    from src.pipeline import load_scenarios

    kg = KnowledgeGraph.load(path_of(cfg, "kg"))
    scenarios = load_scenarios(cfg)
    bad = 0
    for sid, problems in validate_all(scenarios, kg).items():
        sc = next(s for s in scenarios if s["id"] == sid)
        info = kg.chapter_info(int(sc["capitulo_corte"])) or {}
        print(f"{'OK ' if not problems else 'ERR'} {sid:15} corte={sc['capitulo_corte']:>5} arco={info.get('arc', '?')}")
        for p in problems:
            print(f"      - {p}")
        bad += bool(problems)
    raise SystemExit(1 if bad else 0)


def cmd_stats(args, cfg):
    import pandas as pd

    from src.eval.report import load_gen_index, load_scores, ranking_check, scenario_table, write_tables
    from src.eval.stats import analyze

    results = path_of(cfg, "results")
    rows = load_scores(results, args.run, args.judge)
    if not rows:
        raise SystemExit(f"No hay puntuaciones en {', '.join(args.run)}")
    out_dir = Path(args.out) if args.out else (results / args.run[0] if len(args.run) == 1 else results / "stats_multi")
    df = pd.DataFrame(rows).drop(columns=["items", "verdicts", "kg_errors"], errors="ignore")
    metrics = ["contradiction_rate", "contradiction_rate_upper", "temporal_violations", "consistency_score",
               "quality_score", "style_score", "tokens", "seconds"]
    if args.por_config:
        df["system"] = [f"{s} · {c}" if s == "S2" and df.loc[df["system"] == "S2", "config"].nunique() > 1 else s
                        for s, c in zip(df["system"], df["config"])]
    report = analyze(df, metrics)
    report["ranking_cota_pesimista"] = ranking_check(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "stats.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    table = scenario_table(rows, load_gen_index(results, args.run))
    csv_path, md_path = write_tables(table, out_dir)
    for m, r in report.items():
        if m != "ranking_cota_pesimista":
            print(f"\n{m}: medias {r['means']}  |  Friedman p={r['friedman'].get('p')}")
    rk = report["ranking_cota_pesimista"]
    print(f"\nOrden por tasa: {rk.get('primary_order')}  |  por cota pesimista: {rk.get('upper_order')}  ->  "
          f"{'mismo orden' if rk.get('same_order') else 'ORDEN DISTINTO'}")
    print(f"Informe completo: {out}\nTabla por escenario: {csv_path} y {md_path}")


def main():
    cfg_default = None
    p = argparse.ArgumentParser(description="TFM — multi-agente + RAG narrativo (One Piece)")
    p.add_argument("--config", default=cfg_default, help="Ruta a config.yaml (por defecto, la del repo)")
    sub = p.add_subparsers(dest="cmd")

    s = sub.add_parser("ingest"); s.add_argument("--xml"); s.add_argument("--max_pages", type=int); s.set_defaults(fn=cmd_ingest)
    s = sub.add_parser("eda"); s.set_defaults(fn=cmd_eda)
    s = sub.add_parser("build-kg")
    s.add_argument("--no-voice-cards", dest="no_voice_cards", action="store_true",
                   help="conserva voice_cards.json (borrador que se revisa a mano) en vez de regenerarlo")
    s.add_argument("--no-chunks", dest="no_chunks", action="store_true", help="no vuelve a trocear el corpus")
    s.set_defaults(fn=cmd_build_kg)
    s = sub.add_parser("index"); s.add_argument("--backend", choices=["memory", "chroma", "qdrant"])
    s.add_argument("--rechunk", action="store_true")
    s.add_argument("--copy-from", dest="copy_from", choices=["chroma", "memory"],
                   help="copia los vectores ya calculados de otro backend (sin re-embeber)")
    s.set_defaults(fn=cmd_index)
    s = sub.add_parser("models"); s.add_argument("--profile"); s.set_defaults(fn=cmd_models)
    s = sub.add_parser("pilot"); s.add_argument("--profiles", nargs="+", default=["qwen", "gemma", "bonsai"]); s.set_defaults(fn=cmd_pilot)
    s = sub.add_parser("generate"); s.add_argument("--run")
    s.add_argument("-i", "--interactive", action="store_true", help="menú por pantalla (sistemas, modelos, escenarios)")
    s.add_argument("--role-model", action="append", metavar="AGENTE=PERFIL",
                   help="modelo propio de un agente de S2 (archivista|planificador|guionista|revisor); repetible")
    s.add_argument("--systems", nargs="+", choices=["S0", "S1", "S2"], help="por defecto, los tres")
    s.add_argument("--profile"); s.add_argument("--backend", choices=["memory", "chroma", "qdrant"])
    s.add_argument("--scenarios", nargs="+"); s.add_argument("--limit", type=int); s.set_defaults(fn=cmd_generate)
    s = sub.add_parser("evaluate"); s.add_argument("--gen", required=True); s.add_argument("--judge")
    s.add_argument("--backend", choices=["memory", "chroma", "qdrant"]); s.set_defaults(fn=cmd_evaluate)
    s = sub.add_parser("export"); s.add_argument("--run", nargs="+"); s.add_argument("--gen")
    s.add_argument("--blind", action="store_true", help="textos anonimizados y plantillas de anotación (calibración humana)")
    s.add_argument("--out", help="con --blind: carpeta de salida dentro de results/"); s.add_argument("--seed", type=int, default=42)
    s.add_argument("--scenarios", nargs="+"); s.add_argument("--systems", nargs="+", choices=["S0", "S1", "S2"])
    s.add_argument("--force", action="store_true", help="con --blind: sobrescribe aunque ya haya anotaciones rellenadas")
    s.set_defaults(fn=cmd_export)
    s = sub.add_parser("agreement"); s.add_argument("--annotations", required=True)
    s.add_argument("--runs", nargs="+", help="por defecto, las de blind_key.csv")
    s.add_argument("--key"); s.add_argument("--judge"); s.add_argument("--out"); s.set_defaults(fn=cmd_agreement)
    s = sub.add_parser("validate-scenarios"); s.set_defaults(fn=cmd_validate_scenarios)
    s = sub.add_parser("stats"); s.add_argument("--run", nargs="+", required=True); s.add_argument("--judge")
    s.add_argument("--out")
    s.add_argument("--por-config", action="store_true",
                   help="una columna por (sistema, configuración): separa S2 Qwen de S2 mixto en vez de promediarlos")
    s.set_defaults(fn=cmd_stats)

    sub.add_parser("menu", help="menú principal interactivo (lo mismo que ejecutar sin argumentos)")

    args = p.parse_args()
    cfg = load_config(args.config)
    if args.cmd in (None, "menu"):  # sin subcomando: menú principal con todas las tareas
        from src.main_menu import run_main_menu

        commands = {"ingest": cmd_ingest, "eda": cmd_eda, "build_kg": cmd_build_kg, "index": cmd_index,
                    "models": cmd_models, "pilot": cmd_pilot, "generate": cmd_generate, "evaluate": cmd_evaluate,
                    "export": cmd_export, "agreement": cmd_agreement, "validate_scenarios": cmd_validate_scenarios,
                    "stats": cmd_stats}
        run_main_menu(cfg, commands)
        return
    args.fn(args, cfg)


if __name__ == "__main__":
    main()
