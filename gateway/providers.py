"""Provider adapters. Each returns an OpenAI-style chat completion dict."""
from __future__ import annotations

import os
import random
import time

import httpx


class ProviderError(Exception):
    def __init__(self, kind: str, retryable: bool, msg: str = ""):
        super().__init__(msg or kind)
        self.kind, self.retryable = kind, retryable


class Provider:
    def chat(self, model: str, messages: list[dict], params: dict) -> dict:  # pragma: no cover
        raise NotImplementedError


class OpenAICompatible(Provider):
    """OpenAI, Groq, Together, vLLM, Ollama (/v1) all speak this protocol."""

    def __init__(self, base_url: str, api_key_env: str | None, timeout: float):
        self.base = base_url.rstrip("/")
        self.key = os.getenv(api_key_env, "") if api_key_env else ""
        self.http = httpx.Client(timeout=timeout)

    def chat(self, model, messages, params):
        try:
            r = self.http.post(f"{self.base}/chat/completions",
                               headers={"Authorization": f"Bearer {self.key}"},
                               json={"model": model, "messages": messages, **params})
        except httpx.TimeoutException as e:
            raise ProviderError("timeout", True, str(e))
        except httpx.HTTPError as e:
            raise ProviderError("network", True, str(e))
        if r.status_code == 429:
            raise ProviderError("rate_limited", True)
        if r.status_code >= 500:
            raise ProviderError(f"http_{r.status_code}", True)
        if r.status_code >= 400:
            raise ProviderError(f"http_{r.status_code}", False, r.text[:200])
        return r.json()


class Anthropic(Provider):
    """Claude Messages API, converted to the OpenAI response shape."""

    def __init__(self, api_key_env: str, timeout: float):
        self.key = os.getenv(api_key_env, "")
        self.http = httpx.Client(timeout=timeout)

    def chat(self, model, messages, params):
        system = "\n".join(m["content"] for m in messages if m["role"] == "system")
        msgs = [m for m in messages if m["role"] != "system"]
        try:
            r = self.http.post("https://api.anthropic.com/v1/messages",
                               headers={"x-api-key": self.key, "anthropic-version": "2023-06-01"},
                               json={"model": model, "system": system or None, "messages": msgs,
                                     "max_tokens": params.get("max_tokens", 1024),
                                     "temperature": params.get("temperature", 0)})
        except httpx.TimeoutException as e:
            raise ProviderError("timeout", True, str(e))
        if r.status_code in (429, 529):
            raise ProviderError("rate_limited", True)
        if r.status_code >= 500:
            raise ProviderError(f"http_{r.status_code}", True)
        if r.status_code >= 400:
            raise ProviderError(f"http_{r.status_code}", False, r.text[:200])
        d = r.json()
        return {
            "id": d["id"], "object": "chat.completion", "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant",
                         "content": "".join(b.get("text", "") for b in d["content"])},
                         "finish_reason": d.get("stop_reason")}],
            "usage": {"prompt_tokens": d["usage"]["input_tokens"],
                      "completion_tokens": d["usage"]["output_tokens"]},
        }


class Fake(Provider):
    """Deterministic local provider for tests, demos and load tests: no keys, no cost."""

    def __init__(self, failure_rate: float = 0.0, latency: float = 0.0, fail_with: str = "http_503"):
        self.failure_rate, self.latency, self.fail_with = failure_rate, latency, fail_with
        self.calls = 0

    def chat(self, model, messages, params):
        self.calls += 1
        time.sleep(self.latency)
        if random.random() < self.failure_rate:
            raise ProviderError(self.fail_with, True)
        prompt = " ".join(m["content"] for m in messages)
        text = f"[{model}] echo: {prompt[:80]}"
        return {"id": f"fake-{self.calls}", "object": "chat.completion", "model": model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": max(1, len(prompt) // 4), "completion_tokens": max(1, len(text) // 4)}}


def build_provider(cfg: dict) -> Provider:
    kind = cfg["type"]
    if kind == "openai_compatible":
        return OpenAICompatible(cfg["base_url"], cfg.get("api_key_env"), cfg.get("timeout", 30))
    if kind == "anthropic":
        return Anthropic(cfg["api_key_env"], cfg.get("timeout", 60))
    if kind == "fake":
        return Fake(cfg.get("failure_rate", 0.0), cfg.get("latency", 0.0))
    raise ValueError(f"unknown provider type {kind}")
