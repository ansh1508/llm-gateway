# Leave-one-dataset-out results

10,602 training and validation questions. Each dataset is routed by a router trained on the other nine, with lambda picked on those nine. The test split is not used.

| method | accuracy % | dataset avg % | $ per 1k | cost vs Best Single | accuracy vs Best Single | vs random mix at same cost | gap to Oracle |
|---|---|---|---|---|---|---|---|
| Always gpt-5 = Best Single | 58.9 | 66.0 | 33.60 | +0 | +0.0 | +0.0 | 16.6 |
| kNN, matches Best Single | 54.3 | 57.9 | 11.00 | -67 | -4.6 | -0.8 | 21.2 |
| kNN, best accuracy | 59.7 | 64.4 | 36.21 | +8 | +0.8 | +0.8 | 15.8 |
| Cluster, matches Best Single | 52.7 | 56.8 | 12.83 | -62 | -6.3 | -2.8 | 22.9 |
| Cluster, best accuracy | 58.4 | 65.5 | 39.09 | +16 | -0.5 | -0.6 | 17.1 |
| Logistic, matches Best Single | 54.0 | 58.4 | 13.96 | -58 | -4.9 | -1.6 | 21.5 |
| Logistic, best accuracy | 58.8 | 63.6 | 38.05 | +13 | -0.1 | -0.2 | 16.8 |

95% intervals against Best Single on the same questions:

- **kNN, matches Best Single:** accuracy -5.3 to -3.8 points, cost saving 66% to 69%
- **kNN, best accuracy:** accuracy +0.3 to +1.4 points, cost saving -10% to -6%
- **Cluster, matches Best Single:** accuracy -6.9 to -5.6 points, cost saving 60% to 63%
- **Cluster, best accuracy:** accuracy -0.9 to +0.0 points, cost saving -19% to -14%
- **Logistic, matches Best Single:** accuracy -5.5 to -4.2 points, cost saving 57% to 60%
- **Logistic, best accuracy:** accuracy -0.6 to +0.4 points, cost saving -16% to -11%

## Accuracy along the whole curve

| router | average accuracy % |
|---|---|
| Random mix | 56.3 |
| kNN | 56.5 |
| Cluster | 55.1 |
| Logistic | 55.5 |

## Accuracy on each unseen dataset, at the matching setting

| dataset | questions | gpt-5 % | kNN change | Cluster change | Logistic change |
|---|---|---|---|---|---|
| aime | 56 | 87.5 | -1.8 | -1.8 | -5.4 |
| arenahard | 642 | 69.8 | +0.3 | -0.2 | -0.7 |
| gpqa | 160 | 84.4 | -18.8 | -23.8 | -16.9 |
| hle | 1829 | 26.5 | -15.5 | -16.6 | -15.1 |
| livecodebench | 899 | 86.7 | -18.0 | -18.4 | -15.7 |
| livemathbench | 108 | 80.6 | +0.0 | -0.9 | +0.9 |
| mmlupro | 2572 | 87.6 | -3.2 | -3.3 | -3.1 |
| simpleqa | 3674 | 48.1 | +3.8 | -0.2 | +1.7 |
| swe-bench | 423 | 17.0 | +0.0 | +0.0 | +1.9 |
| tau2 | 239 | 71.5 | -27.6 | -26.4 | -23.0 |

## Cost on each unseen dataset, at the matching setting

| dataset | gpt-5 $ per 1k | kNN $ per 1k | Cluster $ per 1k | Logistic $ per 1k |
|---|---|---|---|---|
| aime | 77.23 | 35.87 | 72.27 | 53.75 |
| arenahard | 36.97 | 17.37 | 27.21 | 20.50 |
| gpqa | 40.21 | 6.91 | 3.54 | 12.74 |
| hle | 63.92 | 8.92 | 8.45 | 11.13 |
| livecodebench | 51.03 | 9.90 | 8.36 | 12.75 |
| livemathbench | 30.74 | 21.57 | 21.75 | 23.12 |
| mmlupro | 11.99 | 5.23 | 3.64 | 5.60 |
| simpleqa | 13.27 | 8.11 | 12.54 | 11.29 |
| swe-bench | 48.05 | 24.73 | 13.91 | 16.91 |
| tau2 | 233.23 | 88.50 | 114.10 | 135.55 |
