# Final results: kNN router on the test split

1,844 questions. The router and both its settings were fixed on training data, and the choice of router was committed, before this split was scored.

| method | accuracy % | dataset avg % | $ per 1k | CostSave % (95% interval) | PerfGain % (95% interval) | points above random mix | gap to Oracle, points |
|---|---|---|---|---|---|---|---|
| Always cheap (qwen3-235b-a22b-2507) | 53.7 | 54.2 | 1.26 | +96.1 (+95.7 to +96.5) | -4.9 (-8.8 to -1.0) | +0.0 | 20.6 |
| Always mid (gpt-5) = Best Single | 56.5 | 63.9 | 32.57 | 0 | 0 | +0.0 | 17.8 |
| Always strong (gemini-2.5-pro) | 57.8 | 62.6 | 61.85 | -89.9 (-104.0 to -77.2) | +2.4 (-1.4 to +6.4) | +0.0 | 16.5 |
| Oracle (upper bound) | 74.2 | 78.3 | 11.74 | +63.9 (+58.9 to +68.5) | +31.5 (+27.9 to +35.5) | +19.6 | 0.0 |
| kNN, matches Best Single | 59.5 | 64.3 | 14.84 | +54.4 (+50.6 to +58.5) | +5.3 (+2.0 to +8.6) | +4.6 | 14.8 |
| kNN, best accuracy | 61.5 | 67.9 | 38.66 | -18.7 (-24.0 to -13.8) | +8.9 (+5.8 to +12.1) | +4.7 | 12.8 |

CostSave and PerfGain compare with always using gpt-5, as relative changes.

![quality vs cost](test.png)

## Where the matching setting wins and loses

| dataset | questions | gpt-5 % | kNN change |
|---|---|---|---|
| aime | 4 | 100.0 | +0.0 |
| arenahard | 108 | 69.4 | +6.9 |
| gpqa | 38 | 86.8 | +0.0 |
| hle | 329 | 25.2 | -6.4 |
| livecodebench | 156 | 85.3 | -0.6 |
| livemathbench | 13 | 69.2 | +0.0 |
| mmlupro | 428 | 86.0 | -1.2 |
| simpleqa | 652 | 46.8 | +11.7 |
| swe-bench | 77 | 9.1 | +3.9 |
| tau2 | 39 | 61.5 | -10.3 |

## How much is just recognising the benchmark

| router | average accuracy % along the curve |
|---|---|
| Random mix | 55.1 |
| Told only the dataset name | 58.1 |
| kNN | 59.2 |

## Next to the paper's published routers

Scored the paper's way: the ten datasets weigh equally, and each router's setting is picked in hindsight on the scored questions. That flatters every row, so these are not the headline numbers.

This project's CostSave here is unstable: the same sum on validation questions gave 14%, not 54%. Small datasets (4 AIME and 13 LiveMathBench test questions) each carry a tenth of the weight.

| router | PerfGain % | CostSave % |
|---|---|---|
| **kNN (this project, 3 models)** | +7.0 | +54.4 |
| Avengers-Pro | +4.0 | +30.5 |
| GraphRouter (PF) | +2.8 | -19.7 |
| RouteLLM | +2.6 | +11.4 |
| FrugalGPT | -9.5 | N/A |
| HybridLLM | -12.7 | N/A |
| OpenRouter | -24.7 | N/A |

N/A: never reaches GPT-5's accuracy. Paper rows are worked out from Tables 12 and 13 of [arXiv 2601.07206](https://arxiv.org/abs/2601.07206); its text quotes a best CostSave of 31.7%. **Not a like-for-like ranking:** the paper averages five random 30% test splits, has 13 candidates (RouteLLM, HybridLLM and FrugalGPT use two), and uses a much larger embedding model. This project uses one 15% split and three models picked on its training data.
