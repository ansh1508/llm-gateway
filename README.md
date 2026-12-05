# llm-gateway

OpenAI-compatible LLM gateway with a cost-aware router (in progress). Runs on free models only: a local Ollama model as `cheap` and Gemini's free tier as `strong`.

Costs shown by the gateway will be **list-price costs** (what the call would cost at the provider's published per-token price), since the live models used here are free.

## Status
- [x] Week 1 day 1: `/v1/chat/completions` with 2 models through LiteLLM
- [ ] Day 2: request log (Postgres)
- [ ] Day 3: timeouts, retries, fallbacks, cooldowns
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

Postgres and Redis (used from day 2): `docker compose up -d postgres redis`.
