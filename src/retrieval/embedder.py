"""Embedders: BGE-M3 (producción) y un embedder determinista sin red (pruebas)."""
from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


class Embedder(Protocol):
    dim: int

    def encode(self, texts: list[str]) -> list[list[float]]: ...


class HashEmbedder:
    """Bolsa de palabras hasheada y normalizada. Sin red ni GPU: para tests y desarrollo."""

    def __init__(self, dim: int = 512):
        self.dim = dim

    def encode(self, texts: list[str]) -> list[list[float]]:
        out = []
        for t in texts:
            v = [0.0] * self.dim
            for tok in _TOKEN_RE.findall(t.lower()):
                h = int(hashlib.md5(tok.encode("utf-8")).hexdigest()[:8], 16)
                v[h % self.dim] += 1.0
            norm = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / norm for x in v])
        return out


class SentenceTransformerEmbedder:
    """BGE-M3 vía sentence-transformers (embeddings densos multilingües, ES <-> EN)."""

    def __init__(self, model_name: str = "BAAI/bge-m3", device: str = "auto",
                 batch_size: int = 16, max_seq_length: int = 512):
        from sentence_transformers import SentenceTransformer

        if device == "auto":
            try:
                import torch

                device = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                device = "cpu"
        self.model = SentenceTransformer(model_name, device=device)
        self.model.max_seq_length = max_seq_length
        self.batch_size = batch_size
        getter = getattr(self.model, "get_embedding_dimension", None) or self.model.get_sentence_embedding_dimension
        self.dim = getter()

    def encode(self, texts: list[str]) -> list[list[float]]:
        vecs = self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                 show_progress_bar=len(texts) > 64)
        return vecs.tolist()


def make_embedder(retrieval_cfg: dict, purpose: str = "index") -> Embedder:
    """``purpose="index"`` usa ``device`` (GPU para indexar); ``"query"`` usa ``query_device`` (CPU por
    defecto: durante la generación la VRAM es para el LLM y consultar es una frase corta)."""
    name = retrieval_cfg.get("embedder", "BAAI/bge-m3")
    if name == "hash":
        return HashEmbedder()
    device = retrieval_cfg.get("query_device" if purpose == "query" else "device", "auto")
    return SentenceTransformerEmbedder(
        name, device, retrieval_cfg.get("batch_size", 16), retrieval_cfg.get("max_seq_length", 512),
    )
