"""Backends opcionales: se omiten si la librería no está instalada."""
import importlib.util
import subprocess
import sys

import pytest

from src.data.chunker import build_chunks
from src.retrieval.embedder import HashEmbedder
from src.retrieval.index import build_index
from src.retrieval.search import Retriever


@pytest.fixture()
def chunks(articles):
    return list(build_chunks(articles, ["appearance", "personality"], ["personality"], 60))


def _check(index, chunks):
    emb = HashEmbedder()
    assert build_index(index, chunks, emb) == len(chunks)
    r = Retriever(index, emb)
    early = r.search("Luffy fights bravely", max_chapter=1, k=10)
    assert early and all(h.metadata["chapter"] <= 1 for h in early)
    assert not any(h.metadata.get("title") == "Yamato" for h in early)
    only = r.search("Ace appears", max_chapter=100, k=5, doc_types=["chapter"])
    assert only and all(h.metadata["doc_type"] == "chapter" for h in only)
    assert build_index(index, chunks, emb) == len(chunks)  # reconstruir no duplica


def _chroma_usable() -> bool:
    """chromadb puede abortar el proceso al importarse (binarios nativos); se prueba en un subproceso."""
    try:
        r = subprocess.run([sys.executable, "-c", "import chromadb; chromadb.EphemeralClient()"],
                           capture_output=True, timeout=120)
        return r.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def test_chroma(tmp_path, chunks):
    if importlib.util.find_spec("chromadb") is None:
        pytest.skip("chromadb no instalado")
    if not _chroma_usable():
        pytest.skip("chromadb no es utilizable en este entorno (el import aborta el proceso)")
    from src.retrieval.index import ChromaIndex

    _check(ChromaIndex(tmp_path / "c", "tcol"), chunks)


def test_qdrant_hybrid(tmp_path, chunks):
    pytest.importorskip("qdrant_client")
    from src.retrieval.index import QdrantIndex

    idx = QdrantIndex(tmp_path / "q", HashEmbedder().dim, "tcol")
    _check(idx, chunks)
    # La parte dispersa aporta coincidencia léxica exacta
    hits = Retriever(idx, HashEmbedder()).search("Shishishi laughing cheerful", max_chapter=100, k=3)
    assert hits and any("Shishishi" in h.text for h in hits)


def test_langgraph_matches_simple_pipeline(articles, kg, cfg):
    pytest.importorskip("langgraph")
    from src.agents.graph import build_pipeline, run_scenario
    from src.agents.state import Deps
    from src.llm.fake import FakeLLM
    from src.retrieval.index import MemoryIndex
    from tests.test_agents_eval import SCENARIO, responder

    emb = HashEmbedder()
    idx = MemoryIndex()
    build_index(idx, list(build_chunks(articles, ["appearance", "personality"], [], 60)), emb)
    outs = []
    for use_lg in (True, False):
        deps = Deps(llm=FakeLLM(responder), kg=kg, retriever=Retriever(idx, emb), cfg=cfg)
        outs.append(run_scenario(deps, SCENARIO, build_pipeline(deps, use_langgraph=use_lg)))
    a, b = outs
    assert a["script"] == b["script"]
    assert a["report"]["plan_revisions"] == b["report"]["plan_revisions"] == 1
    assert [h["step"] for h in a["report"]["history"]] == [h["step"] for h in b["report"]["history"]]
