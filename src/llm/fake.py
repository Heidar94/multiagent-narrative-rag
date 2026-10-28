"""LLM de pega para pruebas: responde con una cola de textos o con una función."""
from __future__ import annotations

from typing import Callable

from .client import LLMResponse, UsageStats, extract_json


class FakeLLM:
    """Misma interfaz que ``LLMClient`` (``chat``/``chat_json``/``stats``) sin red."""

    def __init__(self, responder: Callable[[list[dict]], str] | list[str]):
        self.responder = responder
        self.calls: list[list[dict]] = []
        self.stats = UsageStats()
        self.model = "fake"

    def _next(self, messages: list[dict]) -> str:
        self.calls.append(messages)
        if callable(self.responder):
            return self.responder(messages)
        return self.responder.pop(0) if len(self.responder) > 1 else self.responder[0]

    def chat(self, messages, **kw) -> LLMResponse:
        text = self._next(messages)
        r = LLMResponse(text=text, prompt_tokens=sum(len(m["content"]) // 4 for m in messages),
                        completion_tokens=len(text) // 4, seconds=0.01)
        self.stats.add(r)
        return r

    def chat_json(self, messages, *, validator=None, retries=2, **kw):
        last = None
        for _ in range(retries + 1):
            r = self.chat(messages)
            try:
                obj = extract_json(r.text)
                return validator(obj) if validator else obj
            except ValueError as e:
                last = e
        raise ValueError(f"FakeLLM: JSON inválido: {last}")
