# Validation results

1,831 validation questions. Not final: the test split is still closed.

| method | accuracy % | dataset avg % | $ per 1k | cost vs Best Single | accuracy vs Best Single | vs random mix at same cost | gap to Oracle |
|---|---|---|---|---|---|---|---|
| Always cheap (qwen3-235b-a22b-2507) | 52.8 | 54.6 | 1.05 | -97 | -4.5 | +0.0 | 20.7 |
| Always mid (gpt-5) = Best Single | 57.2 | 64.5 | 31.60 | +0 | +0.0 | +0.0 | 16.2 |
| Always strong (gemini-2.5-pro) | 56.8 | 57.4 | 61.30 | +94 | -0.4 | -0.4 | 16.6 |
| Oracle (upper bound) | 73.5 | 77.2 | 11.51 | -64 | +16.2 | +19.2 | 0.0 |

![quality vs cost](validation.png)
