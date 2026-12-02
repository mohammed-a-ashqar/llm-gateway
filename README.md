# llm-gateway

One **OpenAI-compatible endpoint** in front of Claude, Groq, Ollama and any other OpenAI-compatible provider, adding the things production LLM features need: routing, fallback, caching, budgets, PII redaction and metrics.

| feature | how |
|---|---|
| **cost-aware routing** | `model: "auto"` sends short, simple prompts to a cheap model and long or hard ones (`explain why`, `code`, `sql`...) to a strong model |
| **fallback** | each route is an ordered chain; timeouts, 429 and 5xx are retried with backoff, then the next provider is tried |
| **caching** | identical `temperature: 0` requests are served from an LRU cache at zero cost |
| **budgets** | daily USD limit per API key, checked before the upstream call (HTTP 429 when reached) |
| **privacy** | emails, card numbers and phone numbers are redacted before the prompt leaves your network |
| **observability** | Prometheus metrics: latency histogram, tokens, spend per key and model, cache hits, fallbacks, redactions |

## Load test (`python loadtest.py`)

500 requests against a primary provider that fails 15 % of the time, with a backup provider:

```
requests: 500 | cache hit rate: 84% | errors seen by users: 0
latency p50 0.0 ms | p95 20.6 ms
routes: {'primary/small': 331, 'primary/big': 133, 'backup/small': 36}
```

Every primary failure was absorbed by a retry or by the backup, so users saw no errors, and 84 % of repeated questions never reached a provider.

## Run

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=... GROQ_API_KEY=...       # only the providers you use
uvicorn gateway.app:app --port 8080

curl localhost:8080/v1/chat/completions -H "Authorization: Bearer team-a" \
  -d '{"model":"auto","messages":[{"role":"user","content":"Summarise this ticket"}]}'
curl localhost:8080/metrics
pytest -q
```

Routes, prices (USD per 1M tokens) and budgets live in `config.yaml`. The prices there are examples: update them from each provider's pricing page.
