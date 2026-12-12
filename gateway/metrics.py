"""Prometheus metrics, all derived from the request's log row so metrics and log never disagree."""
from prometheus_client import Counter, Histogram

REQUESTS = Counter("llm_requests_total", "Requests by model that answered and HTTP status", ["model", "status"])
COST = Counter("llm_cost_usd_total", "List-price cost in USD", ["model"])
LATENCY = Histogram(
    "llm_request_latency_seconds", "End-to-end request latency", ["model"],
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 20, 30, 60),
)
CACHE_HITS = Counter("llm_cache_hits_total", "Requests answered from cache", ["type"])
FALLBACKS = Counter("llm_fallbacks_total", "Requests answered by a fallback model", ["from_model", "to_model"])
PROVIDER_ERRORS = Counter("llm_provider_errors_total", "Failed provider calls", ["provider", "error_type"])
ROUTER_OVERHEAD = Histogram(
    "llm_router_overhead_seconds", "Time to embed and route one model=auto request",
    buckets=(0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.25, 1),
)


def observe(row: dict) -> None:
    # Labels only take configured model names, never client input: unbounded label values would blow up Prometheus.
    model = row.get("chosen_model") or "none"
    REQUESTS.labels(model, str(row["status"])).inc()
    LATENCY.labels(model).observe(row["latency_total_ms"] / 1000)
    if row.get("cost_usd"):
        COST.labels(model).inc(row["cost_usd"])
    if row.get("router_overhead_ms") is not None:
        ROUTER_OVERHEAD.observe(row["router_overhead_ms"] / 1000)
    if row.get("cache_status") in ("exact", "semantic"):
        CACHE_HITS.labels(row["cache_status"]).inc()
    if row.get("fallback_used"):
        FALLBACKS.labels(row["routed_model"], model).inc()
    if row.get("provider_error"):
        PROVIDER_ERRORS.labels(model.split("/")[0], row["error_type"]).inc()
