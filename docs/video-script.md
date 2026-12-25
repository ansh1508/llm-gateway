# 2-minute demo script

Before recording: start the gateway on port 8000, plus Prometheus and Grafana. Send a few requests so the dashboard isn't empty. Keep `.env` off screen.

| Time | Show | Say |
|---|---|---|
| 0:00 | README chart | "Most questions don't need an expensive model. This gateway picks the cheapest one likely to get each question right. On held-out benchmark questions it cut cost by 54% and was slightly more accurate than always using GPT-5." |
| 0:20 | Architecture diagram | "It speaks the OpenAI API. A request passes the key, limits and cache, then the router picks a local model or Gemini." |
| 0:40 | Terminal: the same question with `X-Quality: 0`, then `1` | "One header sets the trade-off. At zero it goes to the free local model, at one it goes to Gemini. The response says which model answered." |
| 1:05 | Terminal: run with `GATEWAY_MOCK=1` and `GATEWAY_MOCK_FAIL=strong`, ask for `strong` | "If a provider goes down, the other model answers, and the log records it." |
| 1:20 | Grafana | "Every request is measured: latency, list-price cost, traffic per model, fallbacks." |
| 1:35 | A CI run with both jobs green | "If a change makes routing worse, CI fails." |
| 1:45 | README, "What failed" | "The limit: on unfamiliar kinds of question it does no better than random mixing. It needs training data that looks like your traffic. On my own two models the saving is 17%, because the small one is much weaker. Details are in the README." |
