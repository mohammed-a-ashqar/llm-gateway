import pytest
from fastapi import HTTPException

from gateway.app import Gateway, redact
from gateway.providers import Fake, ProviderError

CFG = {
    "providers": [{"name": "a", "type": "fake"}, {"name": "b", "type": "fake"}],
    "routes": {"cheap": ["a/small", "b/small"], "strong": ["a/big", "b/big"]},
    "router": {"max_chars_cheap": 100, "hard_keywords": ["explain why"]},
    "prices": {"a/small": {"in": 1, "out": 2}, "a/big": {"in": 10, "out": 20}, "b/small": {"in": 1, "out": 2}},
    "budgets": {"default": 1.0},
    "cache": {"size": 10, "ttl_seconds": 60},
    "retries": 1,
    "backoff_seconds": 0,
}


def msg(text):
    return {"model": "auto", "messages": [{"role": "user", "content": text}], "temperature": 0}


def test_routes_simple_prompts_to_cheap_model():
    g = Gateway(CFG)
    assert g.complete("k", msg("hello"))["gateway"]["route"] == "a/small"
    assert g.complete("k", msg("explain why the sky is blue"))["gateway"]["route"] == "a/big"


def test_identical_request_is_cached_and_free():
    g = Gateway(CFG)
    first = g.complete("k", msg("same question"))
    second = g.complete("k", msg("same question"))
    assert first["gateway"]["cache"] == "miss" and second["gateway"]["cache"] == "hit"
    assert second["gateway"]["cost_usd"] == 0 and g.providers["a"].calls == 1


def test_falls_back_when_primary_keeps_failing():
    g = Gateway(CFG)
    g.providers["a"] = Fake(failure_rate=1.0)
    out = g.complete("k", msg("hello"))
    assert out["gateway"]["route"] == "b/small"
    assert g.providers["a"].calls == 2  # one try + one retry, then fallback


def test_budget_blocks_requests_after_limit():
    cfg = {**CFG, "budgets": {"default": 0.0}}
    with pytest.raises(HTTPException) as e:
        Gateway(cfg).complete("k", msg("hello"))
    assert e.value.status_code == 429


def test_pii_never_reaches_the_provider():
    g = Gateway(CFG)
    out = g.complete("k", msg("email me at sara@example.com or +970 599 111 222"))
    text = out["choices"][0]["message"]["content"]
    assert "sara@" not in text and "599" not in text and "[EMAIL]" in text


def test_all_providers_down_returns_502():
    g = Gateway(CFG)
    g.providers["a"] = g.providers["b"] = Fake(failure_rate=1.0)
    with pytest.raises(HTTPException) as e:
        g.complete("k", msg("hello"))
    assert e.value.status_code == 502
