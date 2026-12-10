"""HTTP client for LM Studio (and any OpenAI-compatible server), standard library only.

LM Studio's /api/v0 endpoints return the OpenAI response shape plus `stats` (tokens/s, time to first
token), `model_info` and `runtime`; other servers fall back to /v1 without those fields.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from .config import Settings

ALLOWED_ROLES = {"system", "user", "assistant", "tool"}


class ClientError(RuntimeError):
    pass


@dataclass(frozen=True)
class Completion:
    content: str
    reasoning: str
    finish_reason: str
    tool_calls: tuple
    usage: dict
    stats: dict
    model_info: dict
    runtime: dict
    wall_seconds: float
    raw: dict = field(repr=False)

    @property
    def tokens_per_second(self) -> float | None:
        return self.stats.get("tokens_per_second")

    @property
    def ttft(self) -> float | None:
        return self.stats.get("time_to_first_token")


def normalize_messages(messages: list[dict]) -> list[dict]:
    """Validate and deep-copy, so later edits by the caller cannot change a request that was checked."""
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")
    out = []
    for m in messages:
        if not isinstance(m, dict) or m.get("role") not in ALLOWED_ROLES:
            raise ValueError(f"invalid message: {m!r}")
        out.append(json.loads(json.dumps(m)))
    return out


class LMStudio:
    def __init__(self, settings: Settings):
        self.s = settings
        self._is_lmstudio: bool | None = None

    def _request(self, method: str, path: str, body: Any = None, timeout: float | None = None) -> Any:
        data = None if body is None else json.dumps(body, ensure_ascii=False).encode()
        req = urllib.request.Request(
            self.s.base_url + path,
            data=data,
            method=method,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.s.api_key}"},
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(req, timeout=timeout or self.s.request_timeout) as r:
                raw = r.read()
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:2000]
            raise ClientError(f"{method} {path} -> HTTP {e.code}: {detail}") from e
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            raise ClientError(f"{method} {path} failed: {e} (is the LM Studio server running? `lms server start`)") from e
        return json.loads(raw) if raw else None

    def is_lmstudio(self) -> bool:
        if self._is_lmstudio is None:
            try:
                self._request("GET", "/api/v1/models", timeout=10)
                self._is_lmstudio = True
            except ClientError:
                self._is_lmstudio = False
        return self._is_lmstudio

    def ping(self) -> bool:
        try:
            self._request("GET", "/v1/models", timeout=5)
            return True
        except ClientError:
            return False

    def models(self) -> list[dict]:
        """Downloaded models with loaded instances (LM Studio) or the plain /v1/models list."""
        if self.is_lmstudio():
            return self._request("GET", "/api/v1/models")["models"]
        return [{"key": m["id"], "type": "llm", "loaded_instances": [{"id": m["id"]}]} for m in self._request("GET", "/v1/models")["data"]]

    def loaded_ids(self) -> set[str]:
        return {i["id"] for m in self.models() for i in m.get("loaded_instances", [])}

    def load(self, model: str, context_length: int | None = None, **extra) -> dict:
        body = {"model": model, "echo_load_config": True, **extra}
        if context_length:
            body["context_length"] = context_length
        return self._request("POST", "/api/v1/models/load", body)

    def unload(self, instance_id: str) -> dict:
        return self._request("POST", "/api/v1/models/unload", {"instance_id": instance_id})

    def chat(
        self,
        model: str,
        messages: list[dict],
        *,
        temperature: float = 0.0,
        max_tokens: int = 512,
        seed: int | None = 0,
        response_format: dict | None = None,
        tools: list[dict] | None = None,
        stop: list[str] | None = None,
        extra: dict | None = None,
    ) -> Completion:
        body: dict[str, Any] = {
            "model": model,
            "messages": normalize_messages(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if seed is not None:
            body["seed"] = seed
        if response_format:
            body["response_format"] = response_format
        if tools:
            body["tools"] = tools
        if stop:
            body["stop"] = stop
        body.update(extra or {})
        path = "/api/v0/chat/completions" if self.is_lmstudio() else "/v1/chat/completions"
        t = time.perf_counter()
        r = self._request("POST", path, body)
        wall = time.perf_counter() - t
        choice = r["choices"][0]
        msg = choice.get("message") or {}
        return Completion(
            content=msg.get("content") or "",
            reasoning=msg.get("reasoning_content") or msg.get("reasoning") or "",
            finish_reason=choice.get("finish_reason") or "",
            tool_calls=tuple(msg.get("tool_calls") or ()),
            usage=r.get("usage") or {},
            stats=r.get("stats") or {},
            model_info=r.get("model_info") or {},
            runtime=r.get("runtime") or {},
            wall_seconds=wall,
            raw=r,
        )

    def embed(self, model: str, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        r = self._request("POST", "/v1/embeddings", {"model": model, "input": texts})
        data = sorted(r["data"], key=lambda d: d["index"])
        if len(data) != len(texts):
            raise ClientError(f"embedding count mismatch: sent {len(texts)}, got {len(data)}")
        return [d["embedding"] for d in data]
