"""Cliente de LM Studio (API compatible con OpenAI) sin dependencias más allá de ``requests``.

* ``chat``: una llamada, con soporte de ``response_format`` (JSON schema) y ``tools``.
* ``chat_json``: pide JSON, lo extrae de forma tolerante y reintenta con un mensaje de reparación.
* ``stats``: llamadas, tokens y segundos acumulados (métrica de coste del experimento).
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


class LLMError(RuntimeError):
    pass


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[dict] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    raw_message: dict = field(default_factory=dict)


@dataclass
class UsageStats:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0

    def add(self, r: LLMResponse) -> None:
        self.calls += 1
        self.prompt_tokens += r.prompt_tokens
        self.completion_tokens += r.completion_tokens
        self.seconds += r.seconds

    def snapshot(self) -> dict:
        return {"calls": self.calls, "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens, "seconds": round(self.seconds, 2)}

    def delta(self, before: dict) -> dict:
        now = self.snapshot()
        return {k: round(now[k] - before[k], 2) if k == "seconds" else now[k] - before[k] for k in now}


def strip_thinking(text: str) -> str:
    """Quita bloques ``<think>...</think>`` (también si el cierre falta)."""
    text = _THINK_RE.sub("", text or "")
    if "<think>" in text:
        text = text.split("<think>", 1)[0]
    return text.strip()


def extract_json(text: str) -> Any:
    """Extrae el primer objeto/array JSON de un texto (vallas ```json, comas finales...)."""
    text = strip_thinking(text)
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    candidates = [fence.group(1)] if fence else []
    candidates.append(text)
    for cand in candidates:
        cand = cand.strip()
        for opener, closer in (("{", "}"), ("[", "]")):
            start = cand.find(opener)
            while start != -1:
                end = _matching(cand, start, opener, closer)
                if end != -1:
                    chunk = cand[start : end + 1]
                    for attempt in (chunk, re.sub(r",\s*([}\]])", r"\1", chunk)):
                        try:
                            return json.loads(attempt)
                        except json.JSONDecodeError:
                            continue
                start = cand.find(opener, start + 1)
    raise ValueError("No se encontró JSON válido en la respuesta del modelo")


def _matching(s: str, start: int, opener: str, closer: str) -> int:
    depth, in_str, esc = 0, False, False
    for i in range(start, len(s)):
        ch = s[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == opener:
            depth += 1
        elif ch == closer:
            depth -= 1
            if depth == 0:
                return i
    return -1


class LLMClient:
    def __init__(self, profile: dict, session: Any | None = None):
        import requests

        self.profile = profile
        self.model = profile["model"]
        self.base_url = profile["base_url"].rstrip("/")
        self.temperature = profile.get("temperature", 0.7)
        self.max_tokens = profile.get("max_tokens", 4096)
        self.timeout = profile.get("timeout", 900)
        self.retries = profile.get("retries", 2)
        self.off_hint = profile.get("reasoning_off_hint", "")
        self.extra_body = profile.get("extra_body") or {}
        self.session = session or requests.Session()
        self.session.headers.update({"Authorization": f"Bearer {profile.get('api_key', 'lm-studio')}"})
        self.stats = UsageStats()

    # -------------------------------------------------------------- utilidades
    def list_models(self) -> list[str]:
        r = self.session.get(f"{self.base_url}/models", timeout=30)
        r.raise_for_status()
        return [m["id"] for m in r.json().get("data", [])]

    def _apply_hint(self, messages: list[dict]) -> list[dict]:
        if not self.off_hint:
            return messages
        msgs = [dict(m) for m in messages]
        for m in reversed(msgs):
            if m["role"] == "user":
                m["content"] = f"{m['content']}\n{self.off_hint}"
                break
        return msgs

    # -------------------------------------------------------------- llamadas
    def chat(self, messages: list[dict], *, temperature: float | None = None, max_tokens: int | None = None,
             json_schema: dict | None = None, tools: list[dict] | None = None) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": self._apply_hint(messages),
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": max_tokens or self.max_tokens,
            "stream": False,
            **self.extra_body,
        }
        if json_schema:
            payload["response_format"] = {"type": "json_schema",
                                          "json_schema": {"name": "respuesta", "strict": True, "schema": json_schema}}
        if tools:
            payload["tools"] = tools
        last_err: Exception | None = None
        for attempt in range(self.retries + 1):
            t0 = time.time()
            try:
                resp = self.session.post(f"{self.base_url}/chat/completions", json=payload, timeout=self.timeout)
                if resp.status_code >= 400:
                    raise LLMError(f"HTTP {resp.status_code}: {resp.text[:300]}")
                data = resp.json()
                msg = data["choices"][0]["message"]
                usage = data.get("usage") or {}
                out = LLMResponse(
                    text=strip_thinking(msg.get("content") or ""),
                    tool_calls=msg.get("tool_calls") or [],
                    prompt_tokens=usage.get("prompt_tokens", 0),
                    completion_tokens=usage.get("completion_tokens", 0),
                    seconds=time.time() - t0,
                    raw_message=msg,
                )
                self.stats.add(out)
                return out
            except Exception as e:  # noqa: BLE001 - se reintenta ante cualquier fallo de red/servidor
                last_err = e
                time.sleep(min(2 * (attempt + 1), 10))
        raise LLMError(f"Fallo al llamar a {self.base_url}: {last_err}")

    def chat_json(self, messages: list[dict], *, validator: Callable[[Any], Any] | None = None,
                  retries: int = 2, json_schema: dict | None = None, **kw) -> Any:
        """Devuelve el JSON (validado) de la respuesta. ``validator`` lanza ``ValueError`` si no sirve."""
        msgs = list(messages)
        last: Exception | None = None
        for _ in range(retries + 1):
            resp = self.chat(msgs, json_schema=json_schema, **kw)
            try:
                obj = extract_json(resp.text)
                return validator(obj) if validator else obj
            except ValueError as e:
                last = e
                msgs = msgs + [
                    {"role": "assistant", "content": resp.text[:4000]},
                    {"role": "user", "content": f"Tu respuesta no es válida: {e}. Responde SOLO con el JSON "
                                                "corregido, sin texto adicional ni bloques de código."},
                ]
        raise LLMError(f"El modelo no devolvió JSON válido tras {retries + 1} intentos: {last}")


def make_client(profile: dict) -> LLMClient:
    return LLMClient(profile)
