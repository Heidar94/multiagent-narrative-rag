import pytest

from src.data.chunker import build_chunks
from src.llm.client import LLMClient, extract_json, strip_thinking
from src.retrieval.embedder import HashEmbedder
from src.retrieval.index import MemoryIndex, build_index, rrf_fuse, sparse_vector
from src.retrieval.search import Retriever, format_hit


@pytest.fixture()
def retriever(articles):
    chunks = list(build_chunks(articles, ["appearance", "personality"], ["personality"], 60))
    emb = HashEmbedder()
    idx = MemoryIndex()
    build_index(idx, chunks, emb)
    return Retriever(idx, emb)


def test_temporal_filter(retriever):
    hits = retriever.search("Luffy fights bravely", max_chapter=1, k=20)
    assert hits and all(h.metadata["chapter"] <= 1 for h in hits)
    assert not any(h.metadata.get("title") == "Yamato" for h in hits)  # debuta en el 9
    later = retriever.search("Luffy fights bravely", max_chapter=100, k=50)
    assert any(h.metadata.get("title") == "Yamato" for h in later)


def test_doc_type_filter_and_format(retriever):
    hits = retriever.search("Chapter notes", max_chapter=10, k=5, doc_types=["chapter"])
    assert hits and all(h.metadata["doc_type"] == "chapter" for h in hits)
    assert format_hit(hits[0]).startswith("[Cap. ")


def test_memory_index_persistence(tmp_path, articles):
    chunks = list(build_chunks(articles, ["appearance"], [], 60))
    emb = HashEmbedder()
    idx = MemoryIndex(tmp_path / "idx")
    build_index(idx, chunks, emb)
    again = MemoryIndex(tmp_path / "idx")
    assert again.count() == len(chunks)
    assert again.search(emb.encode(["Luffy"])[0], "Luffy", 3, max_chapter=1)


def test_sparse_and_rrf():
    idx, val = sparse_vector("The Gomu Gomu no Mi gives rubber powers, rubber!")
    assert len(idx) == len(val) and idx == sorted(idx)
    scores = rrf_fuse([["a", "b", "c"], ["b", "a", "d"]])
    assert scores["a"] == pytest.approx(scores["b"]) and scores["d"] < scores["a"]


def test_extract_json_tolerant():
    assert extract_json('Claro:\n```json\n{"a": [1, 2,],}\n```') == {"a": [1, 2]}
    assert extract_json('<think>hmm {"x":1}</think> {"ok": true} fin') == {"ok": True}
    assert extract_json('texto con llave { rota y luego {"b": "}"}') == {"b": "}"}
    with pytest.raises(ValueError):
        extract_json("sin json")
    assert strip_thinking("<think>pensando") == ""


class _Resp:
    def __init__(self, data, status=200):
        self._d, self.status_code, self.text = data, status, str(data)

    def json(self):
        return self._d


class _Session:
    def __init__(self, replies):
        self.replies, self.headers, self.payloads = replies, {}, []

    def post(self, url, json, timeout):
        self.payloads.append(json)
        return self.replies.pop(0)


def _ok(text, **extra):
    return _Resp({"choices": [{"message": {"content": text, **extra}}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}})


def test_client_chat_json_repairs_and_counts():
    s = _Session([_ok("nada de json"), _ok('{"a": 1}')])
    c = LLMClient({"model": "m", "base_url": "http://x/v1", "retries": 0, "reasoning_off_hint": "/no_think"}, session=s)
    assert c.chat_json([{"role": "user", "content": "hola"}]) == {"a": 1}
    assert c.stats.calls == 2 and c.stats.completion_tokens == 10
    assert s.payloads[0]["messages"][-1]["content"].endswith("/no_think")
    assert "no es válida" in s.payloads[1]["messages"][-1]["content"]


def test_client_retries_then_fails(monkeypatch):
    from src.llm.client import LLMError

    s = _Session([_Resp({}, 500), _Resp({}, 500)])
    c = LLMClient({"model": "m", "base_url": "http://x/v1", "retries": 1}, session=s)
    monkeypatch.setattr("src.llm.client.time.sleep", lambda *_: None)
    with pytest.raises(LLMError):
        c.chat([{"role": "user", "content": "x"}])
