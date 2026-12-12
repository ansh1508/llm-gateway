# Validation results

1,831 validation questions, used to compare routers. Final numbers: [test.md](test.md).

| method | accuracy % | dataset avg % | $ per 1k | cost vs Best Single | accuracy vs Best Single | vs random mix at same cost | gap to Oracle |
|---|---|---|---|---|---|---|---|
| Always cheap (qwen3-235b-a22b-2507) | 52.8 | 54.6 | 1.05 | -97 | -4.5 | +0.0 | 20.7 |
| Always mid (gpt-5) = Best Single | 57.2 | 64.5 | 31.60 | +0 | +0.0 | +0.0 | 16.2 |
| Always strong (gemini-2.5-pro) | 56.8 | 57.4 | 61.30 | +94 | -0.4 | -0.4 | 16.6 |
| Oracle (upper bound) | 73.5 | 77.2 | 11.51 | -64 | +16.2 | +19.2 | 0.0 |
| kNN, matches Best Single | 57.6 | 60.4 | 15.60 | -51 | +0.4 | +2.7 | 15.9 |
| kNN, best accuracy | 60.9 | 67.0 | 36.70 | +16 | +3.7 | +3.7 | 12.6 |
| Cluster, matches Best Single | 58.2 | 58.7 | 14.44 | -54 | +1.0 | +3.5 | 15.2 |
| Cluster, best accuracy | 61.4 | 68.0 | 35.93 | +14 | +4.2 | +4.2 | 12.1 |
| Logistic, matches Best Single | 57.0 | 59.3 | 15.04 | -52 | -0.2 | +2.2 | 16.4 |
| Logistic, best accuracy | 61.4 | 66.7 | 37.28 | +18 | +4.2 | +4.2 | 12.1 |

95% intervals against Best Single on the same questions:

- **kNN, matches Best Single:** accuracy -1.5 to +2.2 points, cost saving 46% to 55%
- **kNN, best accuracy:** accuracy +2.2 to +5.3 points, cost saving -22% to -11%
- **Cluster, matches Best Single:** accuracy -0.8 to +2.8 points, cost saving 50% to 59%
- **Cluster, best accuracy:** accuracy +2.5 to +5.8 points, cost saving -20% to -9%
- **Logistic, matches Best Single:** accuracy -2.1 to +1.7 points, cost saving 48% to 57%
- **Logistic, best accuracy:** accuracy +2.6 to +5.9 points, cost saving -25% to -12%

![quality vs cost](validation.png)

Dots on a router's curve are the two settings in the table, both picked on training data.

## Where the matching setting wins and loses

| dataset | questions | gpt-5 % | kNN change | Cluster change | Logistic change |
|---|---|---|---|---|---|
| aime | 10 | 70.0 | +0.0 | -10.0 | +0.0 |
| arenahard | 117 | 73.1 | -1.3 | -0.9 | -4.3 |
| gpqa | 26 | 84.6 | -7.7 | -19.2 | -19.2 |
| hle | 324 | 25.3 | -9.6 | -7.4 | -7.7 |
| livecodebench | 163 | 82.8 | -2.5 | -2.5 | -8.0 |
| livemathbench | 16 | 87.5 | +0.0 | +0.0 | +0.0 |
| mmlupro | 436 | 87.4 | -1.6 | +0.0 | -2.5 |
| simpleqa | 643 | 45.6 | +8.9 | +9.2 | +9.0 |
| swe-bench | 75 | 17.3 | +1.3 | +1.3 | +4.0 |
| tau2 | 21 | 71.4 | -28.6 | -28.6 | -23.8 |

## How much is just recognising the benchmark

| router | average accuracy % along the curve |
|---|---|
| Random mix | 55.0 |
| Told only the dataset name | 57.5 |
| kNN | 58.1 |
| Cluster | 58.3 |
| Logistic | 57.6 |
