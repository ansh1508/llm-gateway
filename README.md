# llm-gateway

An OpenAI-compatible LLM gateway that sends each question to the cheapest model likely to get it right. On 1,844 held-out [LLMRouterBench](https://arxiv.org/abs/2601.07206) questions its router **cut cost by 54% and was 3 points more accurate than always using the best single model** (GPT-5). That holds for kinds of question it was trained on, [not for unfamiliar ones](#what-failed-and-what-id-do-next). On the two models it runs live, retrained on their own answers, the saving is [17% for 1.5 points of accuracy](#on-the-live-models).

![Quality vs cost on test questions](results/test.png)

## Results
The test questions were scored once, after the choice of router was committed ([`results/test.md`](results/test.md)):

| method | accuracy | cost per 1k | CostSave (95% interval) | PerfGain (95% interval) | gap to Oracle |
|---|---|---|---|---|---|
| Always cheap (`qwen3-235b-a22b-2507`) | 53.7% | $1.26 | 96% | -4.9% | 20.6 points |
| Always GPT-5 (Best Single) | 56.5% | $32.57 | 0 | 0 | 17.8 points |
| Always strong (`gemini-2.5-pro`) | 57.8% | $61.85 | -90% | +2.4% | 16.5 points |
| **kNN router, set to match GPT-5** | **59.5%** | **$14.84** | **54% (51 to 58)** | **+5.3% (2.0 to 8.6)** | 14.8 points |
| kNN router, set for accuracy | 61.5% | $38.66 | -19% (-24 to -14) | +8.9% (5.8 to 12.1) | 12.8 points |
| Oracle (always picks right) | 74.2% | $11.74 | 64% | +31.5% | 0 |

CostSave and PerfGain are relative to always using GPT-5.

**Read this with the headline number:**
- **It only holds for kinds of questions the router was trained on.** Trained on nine datasets and tested on the tenth, the same setting saves 67% but loses 4.6 points of accuracy, and does no better than sending random shares of traffic to each model. Details below.
- **Most of the gain is recognising the benchmark.** A router told only the dataset name gets about three quarters of kNN's improvement over random mixing. Real traffic has no dataset label.
- **It is an average, not a guarantee per task.** On the test set it gains 11.7 points on SimpleQA, a third of the questions, and loses 6.4 on HLE and 10.3 on τ²-Bench.

### On the live models
The benchmark's models are not the ones behind this gateway, so I asked the live ones 892 benchmark questions, marked the answers and retrained on 629 of them. The other 263 were scored once ([`results/live.md`](results/live.md)):

| method | accuracy | cost per 1k (list price) | saving vs strong (95% interval) | accuracy vs strong (95% interval) |
|---|---|---|---|---|
| Always cheap (`qwen2.5:3b`, local) | 33.1% | $0 | 100% | -49.4 points |
| Always strong (Gemini 3.5 Flash-Lite) | 82.5% | $1.83 | 0 | 0 |
| Router trained on the benchmark's models | 63.5% | $1.09 | 40% (31 to 51) | -19.0 points (-24.3 to -14.1) |
| **Router retrained on the live models** | **81.0%** | **$1.52** | **17% (6 to 28)** | **-1.5 points (-3.0 to -0.4)** |
| Oracle (always picks right) | 84.0% | $0.85 | 54% | +1.5 points |

- **Retraining mattered more than anything else.** Used as it was, the benchmark router would have lost 19 points: it had learned from a far better cheap model.
- **The saving is small because the cheap model is weak** on these exam-style questions, so 95% of them go to `strong`. All of the saving comes from 13 questions, mostly long maths ones, so treat the 17% as rough.
- **The accuracy loss is real**, and a little more than the 1 point the setting aimed for.

## Architecture
```mermaid
flowchart LR
    C[Client<br>OpenAI SDK] --> A[API key, rate limit,<br>daily budget]
    A --> E{{Exact cache}}
    E -- hit --> C
    E -- miss --> R[Router<br>kNN on embeddings]
    R -- easy --> Q[cheap<br>qwen2.5:3b, Ollama]
    R -- hard --> G[strong<br>Gemini 3.5 Flash-Lite]
    Q <-. fallback .-> G
    Q --> C
    G --> C
    A & E --- Redis[(Redis)]
    R --- L[(Postgres<br>request log)]
    L ~~~ P[Prometheus + Grafana]
```

## How routing works
1. The first 64 tokens of a conversation's first message become a vector, using a small embedding model on the CPU.
2. The router finds the most similar questions it was trained on, for which every model's score and cost are known.
3. Each model's average score and cost on those neighbours is the prediction for the new question.
4. The gateway picks the highest `predicted score - λ × predicted cost`, where λ comes from the `X-Quality` header.
5. If that model fails, the other one answers, and the log records it.

## Reliability
Each model gets a 60 s timeout and 2 retries on errors worth retrying (timeouts, 5xx, 429). If a model still fails, the request goes to the other model (`strong` ↔ `cheap`; prompts too long for `cheap` go to `strong`). After 2 failures in a minute, a model is skipped for 60 s, so a broken key stops costing a doomed call. The log records `fallback_used`, `retries` and the model that actually answered.

Try it without any keys: `GATEWAY_MOCK=1` plus `GATEWAY_MOCK_FAIL=strong`, then ask for `strong` and get an answer from `cheap`.

Here `strong` was broken on purpose from about 19:22 to 19:24, with mock models. Its requests moved to `cheap` (bottom right) and every one still returned 200 (top left; the two dips are the gateway restarting to switch the fault on and off):

![Dashboard during a fallback](docs/fallback.png)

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

## Deploy it
`docker-compose.prod.yml` puts [Caddy](https://caddyserver.com) in front with automatic HTTPS. Only `/v1/*`, `/health` and a view-only Grafana are public; `/metrics`, Postgres and Redis are not.

On an Ubuntu VM with Docker, ports 80 and 443 open, and about 8 GB of memory for the local model:
```bash
git clone https://github.com/ansh1508/llm-gateway && cd llm-gateway
cp .env.example .env    # set GEMINI_API_KEY, GATEWAY_KEYS, DOMAIN, POSTGRES_PASSWORD, GRAFANA_ADMIN_PASSWORD
alias dc="docker compose -f docker-compose.yml -f docker-compose.prod.yml"
dc up -d --build
dc exec ollama ollama pull qwen2.5:3b
```
No domain? `DOMAIN=<your IP with dashes>.sslip.io` works for free.

**Public demo key:** add `demo:<secret>` to `GATEWAY_KEYS`. The key named `demo` gets 5 requests a minute per visitor IP, and all visitors share $0.05 a day at list price, so it is safe to publish.

**Secrets:** `.env` is ignored by git. `pre-commit install` adds a secret scan before every commit.

## What failed, and what I'd do next
- **No router beat random mixing on unfamiliar questions.** Trained on nine datasets and tested on the tenth, the same setting loses 4.6 points. A router needs training questions that look like the real traffic.
- **The semantic cache is off.** No setting gave many hits without wrong answers.
- **Switching the live model broke requests silently.** Newer Gemini models refuse `temperature`, so those calls fell back to the small local model and still looked successful. There is a test for it now. An alert on the fallback rate would have caught it sooner.
- **Everyday questions mostly go to `strong` too.** At the default setting even "What is the capital of France?" does, because the router only ever saw exam questions, where `cheap` is usually wrong. `X-Quality: 0.25` or lower sends far more to `cheap`.
- **Next:** log real traffic, get a sample of it marked, and retrain on that. Then add streaming.

**Scaling it:** the gateway keeps no state of its own, so run several copies behind a load balancer, sharing one Redis (limits, budgets, cache) and a managed Postgres. One worker handles about 48 requests a second. I haven't built this.

## Running costs
$0 so far: a local model, Gemini's free tier, free GitHub Actions minutes and benchmark data recorded by others. Costs shown by the gateway are **list prices**, what each call would cost at the provider's published rate.

---

# Details

## Request flow
1. **Auth and limits:** the key must be in `GATEWAY_KEYS`, else 401. Each private key gets `RATE_LIMIT_PER_MIN` requests a minute and `DAILY_BUDGET_USD` of list-price spend per UTC day, else 429. If Redis is down, requests fail with 503 rather than skip the limits.
2. **Exact cache:** a hash of the whole request. A hit is answered from Redis at $0 and doesn't count against the budget. Responses carry `X-Cache: miss` or `exact`. Failures are never cached. An optional semantic cache comes next, off by default (see below).
3. **Route**, only for `model="auto"` (see below).
4. **Provider call** through LiteLLM (see Reliability).
5. **Log:** one Postgres row per request, whatever happened.

## Automatic routing
Ask for `model="auto"` and the gateway picks `cheap` or `strong`. The optional `X-Quality` header, 0 to 1, sets the trade-off: 0 is cheapest, 1 is quality only, and the default 0.5 is the setting tuned to stay within 1 point of always using `strong`. On the held-out live questions, 0.4 sent 14% to `cheap` and 0.25 sent 56%, at 76% and 55% accuracy.

- **A conversation stays on one model.** Routing always uses the first user message, which clients resend every turn, so no state is stored. Changing `X-Quality` partway can change the model, and so can a fallback for that one turn.
- **Every decision is logged:** router version, λ, the predicted score of each candidate and the time taken. `X-Chosen-Model` on the response says which model answered.
- **A broken router never costs an answer:** the request goes to `strong`.
- **Overhead:** 20 ms median, 30 ms p95 (500 benchmark questions, one at a time, on a Windows laptop).

**Trained on these two models' own answers** ([results](#on-the-live-models)). Changing `CHEAP_MODEL` or `STRONG_MODEL` means collecting new answers and retraining: predictions for one model say little about another.

## Semantic cache (off by default)
Set `SEMANTIC_CACHE_THRESHOLD` and a prompt that closely resembles an earlier one is answered from cache (`X-Cache: semantic`). I measured how often that helps and how often it is wrong ([`results/semantic_cache.md`](results/semantic_cache.md), `python -m evals.semantic_cache`):

| similarity needed | paraphrases answered | near misses answered wrongly | benchmark questions matched to a different one |
|---|---|---|---|
| 0.90 | 85% | 13% | 2.7% |
| 0.95 | 38% | 5% | 1.3% |
| 0.98 | 8% | 3% | 0.3% |

No setting gives many hits without wrong answers, so it is off unless you choose it. To the embedding, "how do I enable dark mode" and "how do I disable dark mode" are nearly the same question. The first two columns come from 60 triples I wrote for this, so treat them as rough; the last uses 6,095 real questions.

Guards, all on when the cache is on:
- Only single-shot prompts, never conversations.
- Numbers must match, and prompts over 64 tokens are skipped because the embedding only sees the first 64.
- Entries are per API key, so a near match can't show one caller an answer to another caller's prompt.

## Observability
`docker compose up -d prometheus grafana`, run the gateway on port 8000, then open **http://localhost:3000** (the dashboard is the home page; viewing needs no login, editing needs `admin` / `GRAFANA_ADMIN_PASSWORD`).

Panels: requests per second by status, p50/p95 latency, list-price cost per hour by model, share of traffic per model, cache hit rate, provider errors by provider, fallbacks. Metrics are derived from the same row that goes to the request log, so the two always agree. The `model` label only ever holds configured model names, never what a client typed, so junk requests can't create unlimited series.

`/metrics` has no auth, so the public proxy does not forward it.

See the latest calls:
```powershell
docker compose exec postgres psql -U gateway -c "SELECT created_at, api_key_id, requested_model, status, error_type, cache_status, cost_usd, latency_total_ms FROM request_log ORDER BY created_at DESC LIMIT 10;"
```

## Tests and CI
`python -m pytest -q` runs the tests with mock models (no network, no cost). Tests needing Postgres or Redis skip locally if those aren't running. In CI (`CI=true`) they fail instead, so a broken setup can't pass quietly. The Redis tests always use database 15, which they wipe, never your real data.

`.github/workflows/ci.yml` runs `ruff check` and the full suite on Python 3.12 with Postgres and Redis service containers, on every push to `main` and every pull request. Two more checks run there:
- **Router regression gate** (`python -m evals.router_gate`): scores the committed router on the 263 held-out live-model questions and fails if accuracy or CostSave is more than 1 point below `main` (now 81.0% and 16.7%, for the live models). It compares with `main`'s own copy of the numbers, so a pull request can't lower its own bar.
- **Golden set** (`evals/golden.csv`): 50 known questions sent through a running gateway with `model="auto"`, using promptfoo. Both models are a small Ollama model on the GitHub runner, so the answers are real and free. It passes at 90%; the first clean run scored 96%. It checks that the gateway works end to end, not that routing is good: both tiers are the same model there.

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

### How the numbers are kept honest
- **Best Single is GPT-5**, by the paper's definition (best average across datasets). Gemini 2.5 Pro is about as accurate but costs twice as much, so comparing with it would inflate the saving.
- **Random mix** is the line a router must beat: the accuracy you get by sending random shares of traffic to each model, with no intelligence at all.
- **Settings come from training data only**, by 5-fold cross-validation (`python -m router_training.tune`). Routers were compared on validation and leave-one-dataset-out, and nothing was tuned after the test set was scored.
- **The saving is larger than the paper's best (31.7%)**, so kNN was checked for leakage on validation: no validation question appears in training, shuffled training labels fall to random mixing exactly, and questions without a near-copy in training still save 50%.

### Routers
A router predicts each model's score and cost for a question, then picks the model with the highest `predicted score - λ × predicted cost`. λ = 0 means quality only; a larger λ saves money. Sweeping λ draws the curve.

- **kNN:** averages the 80 most similar training questions.
- **Cluster:** groups training questions into 60 clusters with k-means and uses each cluster's averages (the idea behind Avengers, one of the paper's best routers).
- **Logistic:** one logistic regression per model for P(correct), and a ridge regression for cost. A tie on ArenaHard (score 0.5) counts as half right and half wrong.

| | kNN | Cluster | Logistic |
|---|---|---|---|
| Accuracy along the curve, validation (random mix 55.0%) | 58.1% | 58.3% | 57.6% |
| Accuracy along the curve, **unseen datasets** (random mix 56.3%) | **56.5%** | 55.1% | 55.5% |
| Unseen datasets, set to match GPT-5: accuracy vs GPT-5 | -4.6 points | -6.3 points | -4.9 points |
| Unseen datasets, set to match GPT-5: cost saving | 67% | 62% | 58% |
| Decision time, p95 (after embedding) | 1.2 ms | 0.1 ms | 1.4 ms |
| Size on disk | 12.5 MB | 0.1 MB | under 0.1 MB |

**Why kNN won:** the three are about level on validation, so unseen datasets decided it. There kNN was both more accurate and cheaper than the others at both settings. Cluster is far smaller, but 12.5 MB and 1 ms are small next to embedding the question (27 ms p95).

**Unseen datasets** ([`results/leave_one_dataset_out.md`](results/leave_one_dataset_out.md), `python -m router_training.leave_one_out`): no router usefully beats random mixing. The "matches GPT-5" setting fails because λ is picked on familiar questions, and the router then sends hard, unfamiliar ones to the cheap model: accuracy drops 15 to 28 points on HLE, GPQA, LiveCodeBench and τ²-Bench. This is why week 3 retrains on labels from the live models. One limit: k, the cluster count and the regularisation were tuned once on training data from all ten datasets; only λ was picked again without the held-out one.

### Labels from the live models
`python -m router_training.relabel_live` asks the gateway's own `cheap` and `strong` models up to 1,000 benchmark questions that can be marked automatically (621 MMLU-Pro, 198 GPQA, 121 LiveMathBench, 60 AIME), in random order. It saves each answer as it arrives, carries on where it stopped, and never counts a fallback model's answer. **892 were answered by both models.** I stopped there because Gemini's free tier allows 500 requests a day, before looking at any router result. Scores per question are in [`results/live_labels.csv`](results/live_labels.csv). Gemini 3.5 Flash-Lite ignores `temperature`, so its answers can vary between runs.

Its marking was checked against the benchmark's own scores on about 6,800 recorded answers (`--check`): from Qwen3-235B and Gemini 2.5 Flash: the same mark on 98.5% to 100% of MMLU-Pro and AIME answers, 96% to 98% on LiveMathBench, and 93% to 100% on GPQA. On multiple choice every difference is an answer the benchmark rejected and this accepts, mostly a correct letter written as `\boxed{\text{C}}`. That hardly touches the router's own pool: 3 of its 9,594 multiple-choice marks.

Before running it, start the gateway with `MAX_TOKENS_CAP=8192`, `PROVIDER_TIMEOUT_S=480` and a higher `DAILY_BUDGET_USD` (list price, not real spend), and begin with `--limit 100`.

### The saved router
`python -m router_training.train_live` retrains on those answers and writes `gateway/routing/router.npz` (0.9 MB, committed), so the gateway needs neither the benchmark download nor scikit-learn. It holds the training questions' embeddings (not their text), each model's score and cost on them, k, the λ settings, a version name for the request log, and the embedding model's settings.

- k (40) and λ are cross-validated on the training questions only. The method was fixed before any held-out live question was scored.
- Questions keep the side of the frozen split they already had. Validation and test are scored together, because there are too few of each.
- `gateway.routing.router.load()` refuses a file built with different embedding settings, since those vectors can't be compared.

### Next to the paper's routers
Scored the paper's way: the ten datasets weigh equally, and each router's setting is picked in hindsight.

| router | PerfGain | CostSave |
|---|---|---|
| **kNN, this project, test (validation)** | +7.0% (+5.0%) | 54% (14%) |
| Avengers-Pro | +4.0% | 30.5% |
| GraphRouter (PF) | +2.8% | -19.7% |
| RouteLLM | +2.6% | 11.4% |
| FrugalGPT, HybridLLM, OpenRouter | -9.5%, -12.7%, -24.7% | never match GPT-5 |

**This is not a ranking.** The paper averages five random 30% test splits, has 13 candidate models (some routers use two) and uses a much larger embedding model. This project has one 15% split and three models. With datasets weighted equally, 4 AIME questions count as much as 652 SimpleQA ones, which is why this project's CostSave swings from 14% to 54% between splits. Paper rows are worked out from its Tables 12 and 13; its text quotes 31.7% as the best CostSave.
