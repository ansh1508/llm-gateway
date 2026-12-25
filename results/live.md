# Live-model results

892 benchmark questions answered by the gateway's own models: 629 to train on, 263 held out. k = 40 and lambda were cross-validated on the training questions; the held-out ones were scored once. The default setting is the cheapest within 1 point of `strong` in cross-validation.

| method | accuracy % | $ per 1k | sent to cheap | accuracy vs strong (95%) | saving vs strong (95%) | vs random mix at same cost |
|---|---|---|---|---|---|---|
| Always cheap | 33.1 | 0.00 | 100% | -55.5 to -43.0 | 100% to 100% | +0.0 |
| Always strong | 82.5 | 1.83 | 0% | +0.0 to +0.0 | 0% to 0% | +0.0 |
| Benchmark-trained router | 63.5 | 1.09 | 39% | -24.3 to -14.1 | 31% to 51% | +0.8 |
| Live-trained router, default setting | 81.0 | 1.52 | 5% | -3.0 to -0.4 | 6% to 28% | +6.8 |
| Live-trained router, best accuracy | 82.5 | 1.83 | 0% | +0.0 to +0.0 | 0% to 0% | +0.0 |
| Oracle (always picks right) | 84.0 | 0.85 | 49% | +0.4 to +3.0 | 43% to 64% | +27.9 |

## Both models on all questions

| dataset | questions | cheap % | strong % |
|---|---|---|---|
| aime | 52 | 7.7 | 55.8 |
| gpqa | 169 | 28.4 | 76.9 |
| livemathbench | 101 | 27.7 | 65.3 |
| mmlupro | 570 | 39.5 | 86.8 |
