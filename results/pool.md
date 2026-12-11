# Model pool

From the 8,771 training questions only (validation and test untouched).

| model | accuracy % | $ per 1k | beaten by a cheaper model |
|---|---|---|---|
| deepseek-v3-0324 | 41.24 | 1.46 | no |
| qwen3-235b-a22b-2507 | 53.86 | 2.02 | no |
| deepseek-v3.1-terminus | 44.58 | 2.71 | yes |
| intern-s1 | 37.90 | 3.97 | yes |
| kimi-k2-0905 | 44.89 | 4.29 | yes |
| gemini-2.5-flash | 43.31 | 8.81 | yes |
| qwen3-235b-a22b-thinking-2507 | 52.55 | 10.20 | yes |
| deepseek-r1-0528 | 47.76 | 16.34 | yes |
| glm-4.6 | 45.12 | 17.27 | yes |
| claude-sonnet-4 | 38.88 | 20.10 | yes |
| gpt-5 | 59.27 | 34.02 | no |
| gemini-2.5-pro | 59.78 | 61.82 | no |

Best pools of 2 by oracle accuracy (a router that always picks right):

| pool | oracle accuracy % | oracle $ per 1k |
|---|---|---|
| gpt-5 + gemini-2.5-pro | 70.34 | 31.40 |
| qwen3-235b-a22b-2507 + gpt-5 | 69.96 | 10.44 |
| qwen3-235b-a22b-2507 + gemini-2.5-pro | 69.54 | 13.70 |
| qwen3-235b-a22b-thinking-2507 + gpt-5 | 68.40 | 15.90 |
| qwen3-235b-a22b-thinking-2507 + gemini-2.5-pro | 68.11 | 19.97 |

Best pools of 3 by oracle accuracy (a router that always picks right):

| pool | oracle accuracy % | oracle $ per 1k |
|---|---|---|
| qwen3-235b-a22b-2507 + gpt-5 + gemini-2.5-pro | 76.00 | 14.13 |
| qwen3-235b-a22b-thinking-2507 + gpt-5 + gemini-2.5-pro | 74.62 | 19.18 |
| qwen3-235b-a22b-2507 + deepseek-r1-0528 + gpt-5 | 73.02 | 9.44 |
| qwen3-235b-a22b-2507 + qwen3-235b-a22b-thinking-2507 + gpt-5 | 73.00 | 9.21 |
| kimi-k2-0905 + gpt-5 + gemini-2.5-pro | 72.85 | 15.42 |
