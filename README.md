# llm-gateway

OpenAI-compatible LLM gateway with a cost-aware router (in progress). Runs on free models only: a local Ollama model as `cheap` and Gemini's free tier as `strong`.

Costs shown by the gateway are **list-price costs** (what the call would cost at the provider's published per-token price), since the live models used here are free.

## Status
- [x] Week 1 day 1: `/v1/chat/completions` with 2 models through LiteLLM
- [x] Day 2: request log (Postgres): one row per call, failures included; `X-Request-ID` on every response
- [x] Day 3: timeouts, retries, fallbacks, cooldowns (config in `gateway/providers.py`)
- [x] Day 4: API keys, per-key rate limit and daily budget, exact-match cache (Redis)
- [x] Day 5: Prometheus `/metrics` and a Grafana dashboard
- [ ] Day 6–7: load test, CI
- [ ] Week 2: offline router on LLMRouterBench
- [ ] Week 3: live relabel, `model="auto"`, deploy

## Run it (Windows)
Start Docker Desktop first.
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
copy .env.example .env      # then set GEMINI_API_KEY and a real secret in GATEWAY_KEYS
ollama pull qwen2.5:3b      # the "cheap" model

docker compose up -d postgres redis
python -m pytest -q                         # mock models, no network; Postgres/Redis tests skip if they're down
uvicorn gateway.app:app --reload            # http://127.0.0.1:8000
```

Call it with the secret from `GATEWAY_KEYS`:
```powershell
curl.exe http://127.0.0.1:8000/v1/chat/completions -H "Authorization: Bearer change-me" -H "Content-Type: application/json" -d '{\"model\":\"cheap\",\"messages\":[{\"role\":\"user\",\"content\":\"Say hi\"}]}'
```

Or with the OpenAI SDK: `OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="change-me")`.

## Request flow
1. **Auth and limits:** the key must be in `GATEWAY_KEYS`, else 401. Each key gets `RATE_LIMIT_PER_MIN` requests a minute and `DAILY_BUDGET_USD` of list-price spend per UTC day, else 429. If Redis is down, requests fail with 503 rather than skip the limits.
2. **Exact cache:** a hash of the whole request. A hit is answered from Redis at $0 and doesn't count against the budget. Responses carry `X-Cache: miss` or `exact`. Failures are never cached.
3. **Provider call** through LiteLLM (see Reliability).
4. **Log:** one Postgres row per request, whatever happened.

## Reliability
Each model gets a 60 s timeout and 2 retries on errors worth retrying (timeouts, 5xx, 429). If a model still fails, the request goes to the other model (`strong` ↔ `cheap`; prompts too long for `cheap` go to `strong`). After 2 failures in a minute, a model is skipped for 60 s, so a broken key stops costing a doomed call. The log records `fallback_used`, `retries` and the model that actually answered.

Try it without any keys: `GATEWAY_MOCK=1` plus `GATEWAY_MOCK_FAIL=strong`, then ask for `strong` and get an answer from `cheap`.

## Observability
`docker compose up -d prometheus grafana`, run the gateway on port 8000, then open **http://localhost:3000** (the dashboard is the home page; viewing needs no login, editing needs `admin` / `GRAFANA_ADMIN_PASSWORD`).

Panels: requests per second by status, p50/p95 latency, list-price cost per hour by model, share of traffic per model, cache hit rate, provider errors by provider, fallbacks. Metrics are derived from the same row that goes to the request log, so the two always agree. The `model` label only ever holds configured model names, never what a client typed, so junk requests can't create unlimited series.

`/metrics` has no auth: keep it off the public proxy when deploying.

See the latest calls:
```powershell
docker compose exec postgres psql -U gateway -c "SELECT created_at, api_key_id, requested_model, status, error_type, cache_status, cost_usd, latency_total_ms FROM request_log ORDER BY created_at DESC LIMIT 10;"
```
