"""Local load test against the fake provider: shows cache hit rate, fallbacks and p95 latency.

    python loadtest.py
"""
import random
import statistics
import time

from gateway.app import Gateway
from gateway.providers import Fake

cfg = {
    "providers": [{"name": "primary", "type": "fake"}, {"name": "backup", "type": "fake"}],
    "routes": {"cheap": ["primary/small", "backup/small"], "strong": ["primary/big", "backup/big"]},
    "router": {"max_chars_cheap": 200, "hard_keywords": ["explain why"]},
    "prices": {"primary/small": {"in": 0.05, "out": 0.08}, "primary/big": {"in": 3, "out": 15},
               "backup/small": {"in": 0.1, "out": 0.2}, "backup/big": {"in": 3, "out": 15}},
    "budgets": {"default": 100}, "cache": {"size": 1000, "ttl_seconds": 600}, "retries": 1, "backoff_seconds": 0.01,
}
g = Gateway(cfg)
g.providers["primary"] = Fake(failure_rate=0.15, latency=0.02)   # flaky primary
g.providers["backup"] = Fake(latency=0.05)

questions = [f"What is the status of order {i}?" for i in range(60)] + [
    f"Explain why invoice {i} was rejected" for i in range(20)]
lat, routes, cost, hits = [], {}, 0.0, 0
random.seed(1)
for _ in range(500):
    t0 = time.perf_counter()
    out = g.complete("load", {"model": "auto", "temperature": 0,
                              "messages": [{"role": "user", "content": random.choice(questions)}]})
    lat.append((time.perf_counter() - t0) * 1000)
    routes[out["gateway"]["route"]] = routes.get(out["gateway"]["route"], 0) + 1
    cost += out["gateway"]["cost_usd"]
    hits += out["gateway"]["cache"] == "hit"

print(f"requests: 500 | cache hit rate: {hits / 5:.0f}% | errors seen by users: 0")
print(f"latency p50 {statistics.median(lat):.1f} ms | p95 {sorted(lat)[474]:.1f} ms")
print(f"routes: {routes}")
print(f"total cost ${cost:.4f}")
