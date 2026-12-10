# llm-gateway

OpenAI-compatible LLM gateway with a cost-aware router (in progress). Runs on free models only: a local Ollama model as `cheap` and Gemini's free tier as `strong`.

Costs shown by the gateway will be **list-price costs** (what the call would cost at the provider's published per-token price), since the live models used here are free.

## Status
- [x] Week 1 day 1: `/v1/chat/completions` with 2 models through LiteLLM
- [x] Day 2: request log (Postgres): one row per call, failures included; `X-Request-ID` on every response
- [x] Day 3: timeouts, retries, fallbacks, cooldowns (config in `gateway/providers.py`)
- [ ] Day 4: cache, API keys, rate limits, budget
- [ ] Day 5–7: metrics, load test, CI
- [ ] Week 2: offline router on LLMRouterBench
- [ ] Week 3: live relabel, `model="auto"`, deploy

## Run it (Windows)
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env      # then paste your free Gemini key
ollama pull qwen2.5:3b      # the "cheap" model

python -m pytest -q                         # uses mock models, no network
uvicorn gateway.app:app --reload            # http://127.0.0.1:8000
```

Call it:
```powershell
curl.exe http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" -d '{\"model\":\"cheap\",\"messages\":[{\"role\":\"user\",\"content\":\"Say hi\"}]}'
```

Or with the OpenAI SDK: `OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")`.

Start Docker Desktop, then Postgres and Redis: `docker compose up -d postgres redis`. The request log table is created on startup. Tests in `tests/test_request_log.py` skip if Postgres isn't running.

## Reliability
Each model gets a 60 s timeout and 2 retries on errors worth retrying (timeouts, 5xx, 429). If a model still fails, the request goes to the other model (`strong` ↔ `cheap`; prompts too long for `cheap` go to `strong`). After 2 failures in a minute, a model is skipped for 60 s, so a broken key stops costing a doomed call. The log records `fallback_used`, `retries` and the model that actually answered.

Try it without any keys: `GATEWAY_MOCK=1` plus `GATEWAY_MOCK_FAIL=strong`, then ask for `strong` and get an answer from `cheap`.

See the latest calls:
```powershell
docker compose exec postgres psql -U gateway -c "SELECT created_at, requested_model, status, error_type, cost_usd, latency_total_ms FROM request_log ORDER BY created_at DESC LIMIT 10;"
```
