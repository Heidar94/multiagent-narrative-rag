"""
CLI del proyecto: Sistema multi-agente y RAG para la continuidad narrativa (One Piece).

    python main.py ingest [--max_pages N]     extracción v2 + limpieza (XML -> JSONL)
    python main.py eda                        análisis exploratorio
    python main.py build-kg                   grafo NetworkX + resúmenes + fichas de voz (sin LLM)
    python main.py index [--backend chroma]   chunking + embeddings + índice vectorial
    python main.py models                     modelos disponibles en LM Studio
    python main.py pilot --profiles qwen gemma   prueba piloto de modelos
    python main.py generate --run r1 --systems S0 S1 S2 [--profile qwen] [--backend chroma]
    python main.py evaluate --gen results/r1/gen_qwen-chroma.jsonl [--judge gemma]
    python main.py stats --run r1             Friedman + Wilcoxon/Holm sobre las puntuaciones
"""
import argparse
import json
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

    step_build_kg(cfg)
    step_chunks(cfg)


def cmd_index(args, cfg):
    from src.pipeline import step_chunks, step_index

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


def cmd_generate(args, cfg):
    from src.pipeline import generate, load_scenarios

    scenarios = load_scenarios(cfg, args.scenarios, args.limit)
    generate(cfg, args.run, args.systems, args.profile, args.backend, scenarios)


def cmd_evaluate(args, cfg):
    from src.pipeline import evaluate

    evaluate(cfg, args.gen, args.judge, args.backend)


def cmd_stats(args, cfg):
    import pandas as pd

    from src.eval.stats import analyze

    run_dir = path_of(cfg, "results") / args.run
    rows = []
    for f in sorted(run_dir.glob("scores_*.jsonl")):
        rows += [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise SystemExit(f"No hay puntuaciones en {run_dir}")
    df = pd.DataFrame(rows).drop(columns=["items", "verdicts", "kg_errors"], errors="ignore")
    if args.judge:
        df = df[df["judge"] == args.judge]
    metrics = ["contradiction_rate", "temporal_violations", "consistency_score", "quality_score", "style_score",
               "tokens", "seconds"]
    report = analyze(df, metrics)
    out = run_dir / "stats.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for m, r in report.items():
        print(f"\n{m}: medias {r['means']}  |  Friedman p={r['friedman'].get('p')}")
    print(f"\nInforme completo: {out}")


def main():
    cfg_default = None
    p = argparse.ArgumentParser(description="TFM — multi-agente + RAG narrativo (One Piece)")
    p.add_argument("--config", default=cfg_default, help="Ruta a config.yaml (por defecto, la del repo)")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("ingest"); s.add_argument("--xml"); s.add_argument("--max_pages", type=int); s.set_defaults(fn=cmd_ingest)
    s = sub.add_parser("eda"); s.set_defaults(fn=cmd_eda)
    s = sub.add_parser("build-kg"); s.set_defaults(fn=cmd_build_kg)
    s = sub.add_parser("index"); s.add_argument("--backend", choices=["memory", "chroma", "qdrant"])
    s.add_argument("--rechunk", action="store_true"); s.set_defaults(fn=cmd_index)
    s = sub.add_parser("models"); s.add_argument("--profile"); s.set_defaults(fn=cmd_models)
    s = sub.add_parser("pilot"); s.add_argument("--profiles", nargs="+", default=["qwen", "gemma", "bonsai"]); s.set_defaults(fn=cmd_pilot)
    s = sub.add_parser("generate"); s.add_argument("--run", required=True)
    s.add_argument("--systems", nargs="+", default=["S0", "S1", "S2"], choices=["S0", "S1", "S2"])
    s.add_argument("--profile"); s.add_argument("--backend", choices=["memory", "chroma", "qdrant"])
    s.add_argument("--scenarios", nargs="+"); s.add_argument("--limit", type=int); s.set_defaults(fn=cmd_generate)
    s = sub.add_parser("evaluate"); s.add_argument("--gen", required=True); s.add_argument("--judge")
    s.add_argument("--backend", choices=["memory", "chroma", "qdrant"]); s.set_defaults(fn=cmd_evaluate)
    s = sub.add_parser("stats"); s.add_argument("--run", required=True); s.add_argument("--judge"); s.set_defaults(fn=cmd_stats)

    args = p.parse_args()
    args.fn(args, load_config(args.config))


if __name__ == "__main__":
    main()
