"""LLM gateway: one OpenAI-compatible endpoint in front of several providers.

What it adds on top of calling a provider directly:
  * routing       - cheap model for short/simple prompts, strong model otherwise
  * fallback      - next provider on timeout / 429 / 5xx, with retries and backoff
  * caching       - identical deterministic requests are served from cache
  * budgets       - per-API-key daily spend limit, enforced before the call
  * privacy       - PII redacted from prompts before they leave the network
  * observability - Prometheus metrics for latency, tokens, cost, cache hits and fallbacks

    uvicorn gateway.app:app --port 8080
    curl localhost:8080/v1/chat/completions -H "Authorization: Bearer team-a" \
         -d '{"model":"auto","messages":[{"role":"user","content":"hi"}]}'
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections import OrderedDict
from datetime import date
from pathlib import Path

import yaml
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from gateway.providers import Provider, ProviderError, build_provider

REQUESTS = Counter("llm_requests_total", "Requests", ["provider", "model", "status"])
TOKENS = Counter("llm_tokens_total", "Tokens", ["provider", "model", "kind"])
COST = Counter("llm_cost_usd_total", "Spend in USD", ["api_key", "model"])
LATENCY = Histogram("llm_latency_seconds", "Upstream latency", ["provider", "model"],
                    buckets=(0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32))
CACHE = Counter("llm_cache_total", "Cache lookups", ["result"])
FALLBACKS = Counter("llm_fallbacks_total", "Fallbacks to the next provider", ["from_provider", "reason"])
REDACTIONS = Counter("llm_pii_redactions_total", "PII items removed", ["kind"])

PII = {
    "email": re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),
    "card": re.compile(r"\b(?:\d[ -]?){13,16}\b"),
    "phone": re.compile(r"(?<!\w)\+?\d[\d ()-]{7,}\d"),
}


def redact(text: str) -> str:
    for kind, rx in PII.items():
        text, n = rx.subn(f"[{kind.upper()}]", text)
        if n:
            REDACTIONS.labels(kind).inc(n)
    return text


class LRUCache:
    def __init__(self, size: int, ttl: int):
        self.size, self.ttl, self.data = size, ttl, OrderedDict()

    def get(self, key: str):
        item = self.data.get(key)
        if not item or time.time() - item[0] > self.ttl:
            return None
        self.data.move_to_end(key)
        return item[1]

    def put(self, key: str, value) -> None:
        self.data[key] = (time.time(), value)
        self.data.move_to_end(key)
        while len(self.data) > self.size:
            self.data.popitem(last=False)


class Gateway:
    def __init__(self, config: dict):
        self.cfg = config
        self.providers: dict[str, Provider] = {p["name"]: build_provider(p) for p in config["providers"]}
        self.cache = LRUCache(config["cache"]["size"], config["cache"]["ttl_seconds"])
        self.spend: dict[tuple[str, date], float] = {}

    # ------------------------------------------------------------ routing
    def route(self, model: str, messages: list[dict]) -> list[str]:
        """Return the ordered list of route targets ("provider/model") to try."""
        routes = self.cfg["routes"]
        if model != "auto":
            return routes.get(model, [model])
        chars = sum(len(m.get("content", "")) for m in messages)
        hard = any(w in messages[-1].get("content", "").lower() for w in self.cfg["router"]["hard_keywords"])
        tier = "strong" if hard or chars > self.cfg["router"]["max_chars_cheap"] else "cheap"
        return routes[tier]

    def price(self, target: str, pin: int, pout: int) -> float:
        p = self.cfg["prices"].get(target, {"in": 0, "out": 0})
        return (pin * p["in"] + pout * p["out"]) / 1_000_000

    # ------------------------------------------------------------ main call
    def complete(self, api_key: str, body: dict) -> dict:
        budget = self.cfg["budgets"].get(api_key, self.cfg["budgets"]["default"])
        spent = self.spend.get((api_key, date.today()), 0.0)
        if spent >= budget:
            raise HTTPException(429, f"daily budget of ${budget} reached for this key")

        messages = [{**m, "content": redact(m.get("content", ""))} for m in body["messages"]]
        params = {k: body[k] for k in ("temperature", "max_tokens") if k in body}
        targets = self.route(body.get("model", "auto"), messages)

        cacheable = params.get("temperature", 0) == 0
        key = hashlib.sha256(json.dumps([targets, messages, params], sort_keys=True).encode()).hexdigest()
        if cacheable and (hit := self.cache.get(key)):
            CACHE.labels("hit").inc()
            return {**hit, "gateway": {**hit["gateway"], "cache": "hit", "cost_usd": 0.0}}
        CACHE.labels("miss").inc()

        last_error = None
        for target in targets:
            provider_name, model = target.split("/", 1)
            provider = self.providers[provider_name]
            for attempt in range(self.cfg["retries"] + 1):
                t0 = time.perf_counter()
                try:
                    out = provider.chat(model, messages, params)
                except ProviderError as e:
                    REQUESTS.labels(provider_name, model, e.kind).inc()
                    last_error = e
                    if e.retryable and attempt < self.cfg["retries"]:
                        time.sleep(self.cfg["backoff_seconds"] * 2**attempt)
                        continue
                    FALLBACKS.labels(provider_name, e.kind).inc()
                    break
                LATENCY.labels(provider_name, model).observe(time.perf_counter() - t0)
                REQUESTS.labels(provider_name, model, "ok").inc()
                pin, pout = out["usage"]["prompt_tokens"], out["usage"]["completion_tokens"]
                TOKENS.labels(provider_name, model, "prompt").inc(pin)
                TOKENS.labels(provider_name, model, "completion").inc(pout)
                cost = self.price(target, pin, pout)
                COST.labels(api_key, target).inc(cost)
                self.spend[(api_key, date.today())] = spent + cost
                out["gateway"] = {"route": target, "cache": "miss", "cost_usd": round(cost, 6),
                                  "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}
                if cacheable:
                    self.cache.put(key, out)
                return out
        raise HTTPException(502, f"all providers failed: {last_error}")


def load_config() -> dict:
    return yaml.safe_load(Path(os.getenv("GATEWAY_CONFIG", "config.yaml")).read_text())


app = FastAPI(title="LLM gateway")
_gateway: Gateway | None = None


def gateway() -> Gateway:
    global _gateway
    if _gateway is None:
        _gateway = Gateway(load_config())
    return _gateway


@app.post("/v1/chat/completions")
def chat(body: dict, authorization: str = Header(default="Bearer anonymous")) -> dict:
    return gateway().complete(authorization.removeprefix("Bearer ").strip(), body)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "providers": list(gateway().providers)}


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
