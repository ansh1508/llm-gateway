# llm-gateway

OpenAI-compatible LLM gateway with a cost-aware router (in progress). Runs on free models only: a local Ollama model as `cheap` and Gemini's free tier as `strong`.

Costs shown by the gateway are **list-price costs** (what the call would cost at the provider's published per-token price), since the live models used here are free.

## Status
- [x] Week 1 day 1: `/v1/chat/completions` with 2 models through LiteLLM
- [x] Day 2: request log (Postgres): one row per call, failures included; `X-Request-ID` on every response
- [x] Day 3: timeouts, retries, fallbacks, cooldowns (config in `gateway/providers.py`)
- [x] Day 4: API keys, per-key rate limit and daily budget, exact-match cache (Redis)
- [x] Day 5: Prometheus `/metrics` and a Grafana dashboard
- [x] Day 6: load test against the mock model (results below)
- [x] Day 7: CI (GitHub Actions: ruff + full tests against real Postgres and Redis)
- [x] Week 2 day 1: LLMRouterBench flattened into one table; every flagship accuracy and cost matches the paper
- [x] Week 2 day 2: frozen splits, model pool, query embeddings
- [x] Week 2 day 3: baselines, Oracle and the first quality-vs-cost chart
- [x] Week 2 day 4: kNN router
- [x] Week 2 day 5: cluster router, compared with kNN
- [ ] Week 2 days 6–7: logistic router, leave-one-dataset-out, final test-set results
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

Or run everything in Docker: `docker compose up -d --build` (the gateway reads `.env` if present).

## Tests and CI
`python -m pytest -q` runs 19 tests with mock models (no network, no cost). Tests needing Postgres or Redis skip locally if those aren't running. In CI (`CI=true`) they fail instead, so a broken setup can't pass quietly. The Redis tests always use database 15, which they wipe, never your real data.

`.github/workflows/ci.yml` runs `ruff check` and the full suite on Python 3.12 with Postgres and Redis service containers, on every push to `main` and every pull request.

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

## Gateway overhead (load test)
Locust against the gateway in mock mode, so the "model" answers instantly and costs nothing. Postgres and Redis are on, and every request is a new question, so each one runs the full path: auth, rate limit, budget, cache lookup and write, spend update and log row. **Gateway own time** = total time minus the provider call, taken from the request log.

| Load | Achieved | Failures | Client p50 / p95 | Gateway own p50 / p95 |
|---|---|---|---|---|
| 20 req/s for 3 min, fresh server | 19.8 req/s | 0 | 44 / 83 ms | 14 / ~30 ms |
| 10 req/s | 9.2 req/s | 0 | 70 / 99 ms | 27 / 51 ms |
| 50 req/s | 47.6 req/s | 0 | 130 / 380 ms | 46 / 114 ms |
| 100 req/s | **47.7 req/s (saturated)** | 0 | 1,800 / 4,700 ms | 167 / 275 ms |

Setup: one uvicorn worker on a Windows laptop, with Locust on the same machine competing for CPU, so treat these as rough, not a benchmark.

What I learned:
- At moderate load the gateway adds **about 14 ms median and 30 ms p95** of its own. Memory stayed flat (~394 MB) over the 3-minute run.
- **One worker saturates at about 48 req/s.** Past that, requests queue and latency explodes. Scaling means more workers or instances (Redis and Postgres are already shared state).
- The first requests after startup take up to ~2 s while libraries load.
- After the overload step, latency stayed high until restart. Not investigated yet.
- On Windows, use `127.0.0.1`, not `localhost`: `localhost` tries IPv6 first and each new connection waits ~2 s before falling back. That added multi-second p99s to the first run.

Run it yourself (gateway in mock mode, limits raised so they don't trip):
```powershell
$env:GATEWAY_MOCK="1"; $env:GATEWAY_KEYS="load:load-secret"; $env:RATE_LIMIT_PER_MIN="1000000"; $env:DAILY_BUDGET_USD="1000000"
uvicorn gateway.app:app --port 8000 --log-level warning
```
```powershell
locust -f loadtest/locustfile.py --headless -u 20 -r 20 -t 60s --host http://127.0.0.1:8000
```

## Router training data (LLMRouterBench)
[LLMRouterBench](https://arxiv.org/abs/2601.07206) (Shanghai AI Lab, MIT licence) records every model's answer, score and cost on each benchmark question, so routers can be trained and scored offline for $0.

```powershell
pip install -r requirements-train.txt
mkdir data\llmrouterbench
curl.exe -L -o data\llmrouterbench\bench-release.tar.gz https://huggingface.co/datasets/NPULH/LLMRouterBench/resolve/main/bench-release.tar.gz
tar xzf data\llmrouterbench\bench-release.tar.gz -C data\llmrouterbench
python -m router_training.load_bench
```
The archive is 1.28 GB (6.6 GB unpacked). Its SHA-256 should be `b79f8cde1a6f029c2efa663a3a3b6f7748defb22341fe59f328cebef6648c8f1`. `data/` is not committed.

`load_bench` reads 700 result files into `data/bench.parquet`: 543,732 rows, one per (question, model), with score, cost and tokens. Two runs had ungraded rows and are dropped (one whole SimpleQA re-run of `intern-s1-new`, one MBPP row). It also writes [`results/bench_flagship.md`](results/bench_flagship.md): the main setting the router uses, which is 13 flagship models on 10 datasets, 12,446 questions. All 129 accuracy numbers and 13 cost totals in that table match the paper's Tables 5 and 6 exactly.

Best single model: GPT-5, 65.6% average accuracy at $416 for the whole set. Cheapest: DeepSeek-V3 at $16 (43.3%). No model wins everywhere: Gemini 2.5 Pro and Claude Sonnet 4 lead SWE-Bench (34.6%), where GPT-5 scores 15.8%. That gap is what routing exploits.

### Splits, pool and embeddings
```powershell
python -m router_training.splits          # router_training/splits.csv (committed, frozen)
python -m router_training.pool            # results/pool.md
python -m router_training.embed_queries   # data/embeddings_64.npy, about 4 minutes on a laptop CPU
```
- **Main split:** 8,771 train / 1,831 validation / 1,844 test questions. A question's side comes from a hash of its text, so every model's row and every copy of a question stay together. That matters: 118 questions share their text with another (τ²-Bench repeats one opening line across 49 tasks), and a plain random split would leak them. A test fails if the test set ever changes.
- **Generalisation split:** leave one dataset out, train on nine and test on the tenth.
- **Model pool**, chosen on training questions only ([`results/pool.md`](results/pool.md)): `qwen3-235b-a22b-2507` (cheap), `gpt-5` (mid), `gemini-2.5-pro` (strong). It has the best oracle accuracy of any trio, 76.0% against 59.8% for the best single model, and no cheaper model beats any of the three.
- **Embeddings:** bge-small-en-v1.5 through ONNX Runtime (no PyTorch), first 64 tokens only. With a kNN router on validation data, 64, 128, 256 and 512 tokens routed equally well within noise (about ±1.2 points), but a long prompt takes 27, 53, 87 and 221 ms p95 to embed.

"Best single model" depends on the average used. Averaged over datasets, as the paper does, it is GPT-5. Averaged over questions, GPT-5 and Gemini 2.5 Pro are within about a point of each other, and GPT-5 costs about half as much.

### Evaluation
`python -m router_training.evaluate` writes [`results/validation.md`](results/validation.md) and this chart:

![Quality vs cost on validation questions](results/validation.png)

How the numbers are kept honest:
- **Best Single is GPT-5**, by the paper's definition (best average across datasets). It is also the harder baseline: Gemini 2.5 Pro is about as accurate but costs twice as much, so comparing with it would inflate any savings.
- **Random mix** is the line a router must beat: the accuracy you get by sending random shares of traffic to each model, with no intelligence at all.
- **The test set stays closed** until the final method is chosen. Settings are tuned by cross-validation inside the training set; development results are on validation.

### Routers
A router predicts each model's score and cost for a question, then picks the model with the highest `predicted score - λ × predicted cost`. λ = 0 means quality only; a larger λ saves money. Sweeping λ draws the curve. Settings come from 5-fold cross-validation on training data (`python -m router_training.tune`).

**kNN:** averages the 80 most similar training questions. Predicting cost per question this way clearly beats using each model's average cost, because costs vary so much between questions.

**Cluster:** groups training questions into 60 clusters with k-means and uses each cluster's average score and cost (the idea behind Avengers, one of the paper's best routers).

| | kNN | Cluster |
|---|---|---|
| Average accuracy along the curve, validation | 58.1% | 58.3% |
| Cost saving at the "matches GPT-5" setting | 51% | 54% |
| Decision time, p95 (after embedding) | 1.2 ms | 0.1 ms |
| Size on disk | 13.9 MB | 0.1 MB |

They tie on quality: the difference along the curve is 0.2 points, with a 95% interval of about -0.7 to +1.0. The cluster router is much smaller and its 60-row table can be read by a person. Embedding the question (27 ms p95) dominates the overhead of both.

On validation, kNN tuned to match GPT-5 got 57.6% against 57.2% for **51% less cost** (95% interval: accuracy -1.5 to +2.2 points, saving 46% to 55%). Cluster got 58.2% for **54% less** (accuracy -0.8 to +2.8 points, saving 50% to 59%). Read both with three caveats:
- **Most of the gain is recognising the benchmark.** A router told only the dataset name captures about three quarters or more of either router's improvement over random mixing. Real traffic has no dataset label, so expect less there.
- **The match is an average, not a guarantee per task.** Both gain on SimpleQA and lose on HLE, GPQA and τ²-Bench (tables in [`results/validation.md`](results/validation.md)), and averaged per dataset both are below GPT-5.
- **The saving is larger than the paper's best (31.7%)**, so I checked kNN for leakage: no validation question appears in training, shuffled training labels fall to random mixing exactly, and questions without a near-copy in training still save 50%. The paper uses different averaging and a different pool, so the two figures aren't directly comparable.

See the latest calls:
```powershell
docker compose exec postgres psql -U gateway -c "SELECT created_at, api_key_id, requested_model, status, error_type, cache_status, cost_usd, latency_total_ms FROM request_log ORDER BY created_at DESC LIMIT 10;"
```
