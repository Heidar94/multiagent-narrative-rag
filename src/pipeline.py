"""Pasos de alto nivel del proyecto: datos -> grafo -> índice -> generación -> evaluación."""
from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

from .agents.graph import build_pipeline, run_scenario
from .agents.state import AGENT_ROLES, Deps
from .baselines.llm_only import run_llm_only
from .baselines.rag_only import run_rag_only
from .config import llm_profile, path_of
from .data.chunker import Chunk, build_chunks
from .data.summaries import build_chapter_summaries, load_summaries, save_summaries
from .data.voice_cards import build_voice_cards, load_voice_cards, save_voice_cards
from .export import export_story
from .kg.build_graph import build_graph, load_overrides, save_graph
from .kg.queries import KnowledgeGraph
from .llm.client import LLMClient
from .retrieval.embedder import make_embedder
from .retrieval.index import build_index, open_index
from .retrieval.search import Retriever

SYSTEMS = ("S0", "S1", "S2")


def _log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}")


def load_articles(cfg: dict) -> list[dict]:
    with open(path_of(cfg, "articles"), encoding="utf-8") as f:
        return [json.loads(line) for line in f]


# --------------------------------------------------------------------------- datos derivados
def _backup(path: Path) -> None:
    """Copia ``path`` a ``path.bak`` antes de sobrescribirlo (si existe)."""
    if path.exists():
        shutil.copy2(path, path.with_name(path.name + ".bak"))


def step_build_kg(cfg: dict, voice_cards: bool = True) -> dict:
    """Grafo + resúmenes de capítulo + fichas de voz (todo sin LLM).

    ``voice_cards=False`` conserva ``voice_cards.json`` (son un borrador automático que se revisa a mano).
    Los archivos que se sobrescriben dejan una copia ``.bak``.
    """
    articles = load_articles(cfg)
    with open(path_of(cfg, "redirects"), encoding="utf-8") as f:
        redirects = json.load(f)
    g = build_graph(articles, redirects, load_overrides(path_of(cfg, "kg_overrides")))
    _backup(path_of(cfg, "kg"))
    save_graph(g, path_of(cfg, "kg"))
    summaries = build_chapter_summaries(articles)
    save_summaries(summaries, path_of(cfg, "kg").parent / "chapter_summaries.json")
    cards = None
    if voice_cards:
        _backup(path_of(cfg, "voice_cards"))
        cards = build_voice_cards(articles)
        save_voice_cards(cards, path_of(cfg, "voice_cards"))
    chars = sum(1 for _, d in g.nodes(data=True) if d.get("type") == "character")
    dead = sum(1 for _, d in g.nodes(data=True) if d.get("status") == "deceased")
    info = {"nodes": g.number_of_nodes(), "edges": g.number_of_edges(), "characters": chars,
            "deceased": dead, "chapter_summaries": len(summaries),
            "voice_cards": len(cards) if cards is not None else "conservadas"}
    _log(f"Grafo construido: {info}")
    return info


def step_chunks(cfg: dict) -> int:
    r = cfg["retrieval"]
    chunks = list(build_chunks(load_articles(cfg), r["entity_sections"], r["entity_subpages"], r["chunk_max_words"]))
    out = path_of(cfg, "chunks")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(c.to_json() + "\n")
    _log(f"{len(chunks):,} chunks escritos en {out}")
    return len(chunks)


def load_chunks(cfg: dict) -> list[Chunk]:
    with open(path_of(cfg, "chunks"), encoding="utf-8") as f:
        return [Chunk.from_json(line) for line in f]


def step_index(cfg: dict, backend: str | None = None, embedder=None) -> int:
    r = cfg["retrieval"]
    backend = backend or r["backend"]
    embedder = embedder or make_embedder(r)
    index = open_index(backend, path_of(cfg, "index_dir"), r["collection"], embedder.dim)
    chunks = load_chunks(cfg)
    _log(f"Indexando {len(chunks):,} chunks en {backend} ({r['embedder']})...")
    n = build_index(index, chunks, embedder)
    _log(f"Índice {backend} listo: {n:,} chunks")
    return n


def step_copy_index(cfg: dict, src: str, dst: str) -> int:
    """Copia los vectores YA calculados de un backend a otro (sin volver a embeber ni usar la GPU)."""
    r = cfg["retrieval"]
    base = path_of(cfg, "index_dir")
    if src == "chroma":
        import chromadb

        col = chromadb.PersistentClient(path=str(base / "chroma")).get_collection(r["collection"])
        data = col.get(include=["embeddings", "documents", "metadatas"])
        chunks = [Chunk(i, d, dict(m)) for i, d, m in zip(data["ids"], data["documents"], data["metadatas"])]
        embeddings = [list(map(float, e)) for e in data["embeddings"]]
    elif src == "memory":
        mem = open_index("memory", base, r["collection"])
        chunks, embeddings = mem.chunks, mem.matrix.tolist()
    else:
        raise ValueError(f"Copia desde {src!r} no soportada (usa chroma o memory)")
    index = open_index(dst, base, r["collection"], len(embeddings[0]))
    index.reset()
    for i in range(0, len(chunks), 256):
        index.add(chunks[i : i + 256], embeddings[i : i + 256])
    _log(f"Copiados {index.count():,} chunks de {src} a {dst} (sin re-embeber)")
    return index.count()


# --------------------------------------------------------------------------- dependencias
def resolve_role_profiles(cfg: dict, profile: str | None = None, role_profiles: dict | None = None) -> dict:
    """Modelo propio por agente (``{"guionista": "gemma26"}``). Salen los que coinciden con el perfil general."""
    base = profile or cfg["llm"]["generator"]
    roles = cfg.get("agents", {}).get("role_profiles") or {} if role_profiles is None else role_profiles
    bad = [r for r in roles if r not in AGENT_ROLES]
    if bad:
        raise ValueError(f"Agente desconocido: {bad} (válidos: {list(AGENT_ROLES)})")
    return {r: p for r, p in roles.items() if p and p != base}


def config_label(cfg: dict, profile: str | None = None, backend: str | None = None,
                 role_profiles: dict | None = None) -> str:
    """Nombre de la configuración: ``qwen-chroma`` o, con modelos mixtos, ``qwen+guionista-gemma26-chroma``."""
    base = profile or cfg["llm"]["generator"]
    mix = "".join(f"+{r}-{p}" for r, p in sorted(resolve_role_profiles(cfg, base, role_profiles).items()))
    return f"{base}{mix}-{backend or cfg['retrieval']['backend']}"


def make_deps(cfg: dict, profile: str | None = None, backend: str | None = None, role: str = "generator",
              llm=None, embedder=None, role_profiles: dict | None = None) -> Deps:
    r = cfg["retrieval"]
    backend = backend or r["backend"]
    embedder = embedder or make_embedder(r, purpose="query")
    index = open_index(backend, path_of(cfg, "index_dir"), r["collection"], embedder.dim)
    llm = llm or LLMClient(llm_profile(cfg, profile, role))
    role_llms: dict = {}
    if role == "generator":
        clients: dict[str, LLMClient] = {}
        for agent, name in resolve_role_profiles(cfg, profile, role_profiles).items():
            if name not in clients:
                clients[name] = LLMClient(llm_profile(cfg, name))
            role_llms[agent] = clients[name]
    return Deps(
        llm=llm,
        kg=KnowledgeGraph.load(path_of(cfg, "kg")),
        retriever=Retriever(index, embedder),
        cfg=cfg,
        voice_cards=load_voice_cards(path_of(cfg, "voice_cards")),
        summaries=load_summaries(path_of(cfg, "kg").parent / "chapter_summaries.json"),
        prompts_dir=path_of(cfg, "prompts"),
        role_llms=role_llms,
    )


def load_scenarios(cfg: dict, only: list[str] | None = None, limit: int | None = None) -> list[dict]:
    with open(path_of(cfg, "scenarios"), encoding="utf-8") as f:
        scenarios = [json.loads(line) for line in f if line.strip()]
    if only:
        scenarios = [s for s in scenarios if s["id"] in only]
    return scenarios[:limit] if limit else scenarios


# --------------------------------------------------------------------------- generación
def _done_keys(path: Path) -> set[tuple[str, str]]:
    if not path.exists():
        return set()
    with open(path, encoding="utf-8") as f:
        return {(r["scenario_id"], r["system"]) for r in map(json.loads, filter(None, f.read().splitlines()))}


def generate(cfg: dict, run_id: str, systems: list[str], profile: str | None = None, backend: str | None = None,
             scenarios: list[dict] | None = None, deps: Deps | None = None,
             role_profiles: dict | None = None) -> Path:
    """Genera historias para cada (escenario, sistema). Reanudable: salta lo ya escrito.

    ``role_profiles`` da un modelo distinto a algunos agentes de S2 (S0 y S1 usan siempre el perfil general).
    """
    deps = deps or make_deps(cfg, profile, backend, role_profiles=role_profiles)
    scenarios = scenarios or load_scenarios(cfg)
    config_name = config_label(cfg, profile, backend, role_profiles)
    out_dir = path_of(cfg, "results") / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"gen_{config_name}.jsonl"
    done = _done_keys(out)
    pipeline = build_pipeline(deps) if "S2" in systems else None
    runners = {"S0": run_llm_only, "S1": run_rag_only,
               "S2": lambda d, s: run_scenario(d, s, pipeline)}
    for sc in scenarios:
        for system in systems:
            if (sc["id"], system) in done:
                continue
            _log(f"{config_name} | {sc['id']} | {system}")
            try:
                res = runners[system](deps, sc)
            except Exception as e:  # noqa: BLE001 - un fallo no debe perder el lote nocturno
                _log(f"  ERROR: {e}")
                res = {"scenario_id": sc["id"], "system": system, "script": "", "plan": None,
                       "report": {"error": str(e)[:500]}, "metrics": {}}
            res["config"] = config_name
            with open(out, "a", encoding="utf-8") as f:
                f.write(json.dumps(res, ensure_ascii=False) + "\n")
            try:  # copia legible en Markdown junto al jsonl; nunca debe romper el lote
                export_story(res, out_dir, sc)
            except OSError as e:
                _log(f"  (no se pudo exportar a Markdown: {e})")
    _log(f"Generación terminada: {out}")
    return out


# --------------------------------------------------------------------------- evaluación
def evaluate(cfg: dict, gen_file: str | Path, judge_profile: str | None = None, backend: str | None = None,
             deps: Deps | None = None) -> Path:
    from .eval.judge import Judge

    gen_file = Path(gen_file)
    deps = deps or make_deps(cfg, judge_profile, backend, role="judge")
    judge = Judge(deps, name=judge_profile or cfg["llm"]["judge"])
    scenarios = {s["id"]: s for s in load_scenarios(cfg)}
    out = gen_file.with_name(gen_file.name.replace("gen_", "scores_").replace(".jsonl", f"__{judge.name}.jsonl"))
    done = _done_keys(out)
    with open(gen_file, encoding="utf-8") as f:
        results = [json.loads(line) for line in f if line.strip()]
    for res in results:
        if (res["scenario_id"], res["system"]) in done or not res.get("script"):
            continue
        _log(f"Evaluando {res['config']} | {res['scenario_id']} | {res['system']} (juez {judge.name})")
        score = judge.score(res, scenarios[res["scenario_id"]], res["config"])
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(score, ensure_ascii=False) + "\n")
    _log(f"Puntuaciones: {out}")
    return out
