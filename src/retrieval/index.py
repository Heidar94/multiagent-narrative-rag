"""Índices vectoriales con filtro temporal ``chapter <= N``.

Backends:
  * ``memory``  numpy, cosine; persiste en .npz/.json. Sin dependencias: pruebas y baseline.
  * ``chroma``  ChromaDB, búsqueda densa (BGE-M3).
  * ``qdrant``  Qdrant (modo local), búsqueda HÍBRIDA: densa + dispersa (BM25-like con IDF
                en el servidor), fusionadas con Reciprocal Rank Fusion.

Todos devuelven ``Hit(id, text, metadata, score)`` y aceptan ``max_chapter`` y ``doc_types``.
"""
from __future__ import annotations

import json
import math
import re
import zlib
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from ..data.chunker import Chunk
from .embedder import Embedder

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)
_STOP = {"the", "a", "an", "of", "and", "to", "in", "is", "was", "he", "she", "his", "her", "it", "that", "for",
         "el", "la", "los", "las", "de", "y", "en", "un", "una", "que", "se", "su", "con", "por", "del"}
_SPARSE_BUCKETS = 2 ** 20


@dataclass
class Hit:
    id: str
    text: str
    metadata: dict
    score: float


def _passes(meta: dict, max_chapter: int | None, doc_types: Iterable[str] | None) -> bool:
    if max_chapter is not None and meta.get("chapter", 0) > max_chapter:
        return False
    return not (doc_types and meta.get("doc_type") not in set(doc_types))


class VectorIndex(ABC):
    name = "base"

    @abstractmethod
    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None: ...

    @abstractmethod
    def search(self, query_vec: list[float], query_text: str, k: int,
               max_chapter: int | None = None, doc_types: Iterable[str] | None = None) -> list[Hit]: ...

    @abstractmethod
    def count(self) -> int: ...

    def reset(self) -> None:
        """Vacía el índice (por defecto no hace nada: los backends persistentes lo implementan)."""


# --------------------------------------------------------------------------- memory
class MemoryIndex(VectorIndex):
    name = "memory"

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self.chunks: list[Chunk] = []
        self.matrix = None
        if self.path and (self.path / "chunks.jsonl").exists():
            self._load()

    def reset(self) -> None:
        self.chunks, self.matrix = [], None

    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        import numpy as np

        mat = np.asarray(embeddings, dtype="float32")
        self.matrix = mat if self.matrix is None else np.vstack([self.matrix, mat])
        self.chunks.extend(chunks)
        if self.path:
            self._save()

    def search(self, query_vec, query_text, k, max_chapter=None, doc_types=None) -> list[Hit]:
        import numpy as np

        if self.matrix is None or not self.chunks:
            return []
        q = np.asarray(query_vec, dtype="float32")
        sims = self.matrix @ q
        order = np.argsort(-sims)
        hits: list[Hit] = []
        for i in order:
            c = self.chunks[int(i)]
            if _passes(c.metadata, max_chapter, doc_types):
                hits.append(Hit(c.id, c.text, c.metadata, float(sims[int(i)])))
                if len(hits) >= k:
                    break
        return hits

    def count(self) -> int:
        return len(self.chunks)

    def _save(self) -> None:
        import numpy as np

        self.path.mkdir(parents=True, exist_ok=True)
        np.save(self.path / "matrix.npy", self.matrix)
        with open(self.path / "chunks.jsonl", "w", encoding="utf-8") as f:
            for c in self.chunks:
                f.write(c.to_json() + "\n")

    def _load(self) -> None:
        import numpy as np

        self.matrix = np.load(self.path / "matrix.npy")
        with open(self.path / "chunks.jsonl", encoding="utf-8") as f:
            self.chunks = [Chunk.from_json(line) for line in f]


# --------------------------------------------------------------------------- chroma
def _chroma_where(max_chapter, doc_types):
    conds = []
    if max_chapter is not None:
        conds.append({"chapter": {"$lte": int(max_chapter)}})
    if doc_types:
        dt = list(doc_types)
        conds.append({"doc_type": dt[0]} if len(dt) == 1 else {"doc_type": {"$in": dt}})
    if not conds:
        return None
    return conds[0] if len(conds) == 1 else {"$and": conds}


class ChromaIndex(VectorIndex):
    name = "chroma"

    def __init__(self, path: str | Path, collection: str = "onepiece"):
        import chromadb

        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(self.path))
        self.collection_name = collection
        self.col = self.client.get_or_create_collection(collection, metadata={"hnsw:space": "cosine"})

    def reset(self) -> None:
        self.client.delete_collection(self.collection_name)
        self.col = self.client.get_or_create_collection(self.collection_name, metadata={"hnsw:space": "cosine"})

    def add(self, chunks, embeddings) -> None:
        step = 4000  # límite de lote de Chroma
        for i in range(0, len(chunks), step):
            part = chunks[i : i + step]
            self.col.add(
                ids=[c.id for c in part],
                embeddings=embeddings[i : i + step],
                documents=[c.text for c in part],
                metadatas=[{k: (v if v is not None else "") for k, v in c.metadata.items()} for c in part],
            )

    def search(self, query_vec, query_text, k, max_chapter=None, doc_types=None) -> list[Hit]:
        res = self.col.query(query_embeddings=[query_vec], n_results=k, where=_chroma_where(max_chapter, doc_types))
        hits = []
        for id_, doc, meta, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]):
            hits.append(Hit(id_, doc, meta, 1.0 - float(dist)))
        return hits

    def count(self) -> int:
        return self.col.count()


# --------------------------------------------------------------------------- qdrant (híbrido)
def sparse_vector(text: str) -> tuple[list[int], list[float]]:
    """Vector disperso por frecuencia de términos (el IDF lo aplica Qdrant con ``Modifier.IDF``)."""
    tf: dict[int, int] = {}
    for tok in _TOKEN_RE.findall(text.lower()):
        if tok in _STOP or len(tok) < 2:
            continue
        idx = zlib.crc32(tok.encode("utf-8")) % _SPARSE_BUCKETS
        tf[idx] = tf.get(idx, 0) + 1
    idxs = sorted(tf)
    return idxs, [1.0 + math.log(tf[i]) for i in idxs]


def rrf_fuse(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    """Reciprocal Rank Fusion (Cormack et al., 2009)."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, id_ in enumerate(ranking):
            scores[id_] = scores.get(id_, 0.0) + 1.0 / (k + rank + 1)
    return scores


class QdrantIndex(VectorIndex):
    name = "qdrant"

    def __init__(self, path: str | Path, dim: int, collection: str = "onepiece"):
        from qdrant_client import QdrantClient

        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.client = QdrantClient(path=str(self.path))
        self.collection = collection
        self.dim = dim
        if not self.client.collection_exists(collection):
            self._create()

    def _create(self) -> None:
        from qdrant_client import models as qm

        self.client.create_collection(
            self.collection,
            vectors_config={"dense": qm.VectorParams(size=self.dim, distance=qm.Distance.COSINE)},
            sparse_vectors_config={"sparse": qm.SparseVectorParams(modifier=qm.Modifier.IDF)},
        )

    def reset(self) -> None:
        # En modo local, delete_collection + create_collection deja los puntos viejos: se vacía por filtro.
        from qdrant_client import models as qm

        self.client.delete(self.collection, points_selector=qm.FilterSelector(filter=qm.Filter(must=[])))

    def add(self, chunks, embeddings) -> None:
        from qdrant_client import models as qm

        start = self.count()
        step = 256
        for i in range(0, len(chunks), step):
            points = []
            for j, (c, e) in enumerate(zip(chunks[i : i + step], embeddings[i : i + step])):
                idx, val = sparse_vector(c.text)
                points.append(qm.PointStruct(
                    id=start + i + j,
                    vector={"dense": e, "sparse": qm.SparseVector(indices=idx, values=val)},
                    payload={**c.metadata, "_cid": c.id, "_text": c.text},
                ))
            self.client.upsert(self.collection, points=points)

    def search(self, query_vec, query_text, k, max_chapter=None, doc_types=None) -> list[Hit]:
        from qdrant_client import models as qm

        must = []
        if max_chapter is not None:
            must.append(qm.FieldCondition(key="chapter", range=qm.Range(lte=int(max_chapter))))
        if doc_types:
            must.append(qm.FieldCondition(key="doc_type", match=qm.MatchAny(any=list(doc_types))))
        flt = qm.Filter(must=must) if must else None
        pool = max(k * 4, 20)

        dense = self.client.query_points(self.collection, query=query_vec, using="dense",
                                         query_filter=flt, limit=pool, with_payload=True).points
        idx, val = sparse_vector(query_text)
        sparse = []
        if idx:
            sparse = self.client.query_points(self.collection, query=qm.SparseVector(indices=idx, values=val),
                                              using="sparse", query_filter=flt, limit=pool, with_payload=True).points
        by_id = {str(p.payload["_cid"]): p for p in [*dense, *sparse]}
        fused = rrf_fuse([[str(p.payload["_cid"]) for p in dense], [str(p.payload["_cid"]) for p in sparse]])
        hits = []
        for cid, score in sorted(fused.items(), key=lambda kv: -kv[1])[:k]:
            pl = by_id[cid].payload
            meta = {kk: vv for kk, vv in pl.items() if not kk.startswith("_")}
            hits.append(Hit(cid, pl["_text"], meta, score))
        return hits

    def count(self) -> int:
        return self.client.count(self.collection, exact=True).count


# --------------------------------------------------------------------------- fábrica
def open_index(backend: str, index_dir: str | Path, collection: str = "onepiece", dim: int = 1024) -> VectorIndex:
    base = Path(index_dir) / backend
    if backend == "memory":
        return MemoryIndex(base)
    if backend == "chroma":
        return ChromaIndex(base, collection)
    if backend == "qdrant":
        return QdrantIndex(base, dim, collection)
    raise ValueError(f"Backend desconocido: {backend!r} (memory | chroma | qdrant)")


def build_index(index: VectorIndex, chunks: list[Chunk], embedder: Embedder,
                batch: int = 64, rebuild: bool = True) -> int:
    """Embebe los chunks y los añade al índice. Devuelve el nº de chunks indexados."""
    if rebuild:
        index.reset()
    for i in range(0, len(chunks), batch):
        part = chunks[i : i + batch]
        index.add(part, embedder.encode([c.text for c in part]))
    return index.count()
