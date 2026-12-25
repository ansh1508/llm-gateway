# My LLM router cut cost by 54% on a benchmark, and 17% on my own models

Most questions people send to a large language model don't need a large language model. So I built a gateway that looks at each question and picks the cheapest model likely to get it right.

On 1,844 questions it had never seen, the router cost 54% less than always using GPT-5, the best single model in the test, and was 3 points more accurate. The second half of this post is about why you shouldn't take that number at face value.

## What it is

The gateway speaks the OpenAI API, so an existing app only changes its base URL. Behind it sit two models: a small one running locally for free, and Gemini 3.5 Flash-Lite. Ask for `model="auto"` and it chooses.

Around that is the plumbing a real service needs: API keys, rate limits, daily budgets, a cache, retries, fallback to the other model, a log of every decision, and a dashboard.

## How it decides

Training a router normally means paying many models to answer thousands of questions. I didn't have to. LLMRouterBench publishes the recorded answers, scores and costs of many models on the same questions, so I trained and tested offline for $0.

The router is simple. It turns a question into a vector and finds the 80 most similar questions it has seen. Then it looks at how each model did on those, and what each one cost. One number, λ, says how much a dollar matters against a correct answer.

I also tried clustering and logistic regression. All three were about level. The simplest held up best on unfamiliar questions, so it won.

![Quality vs cost](../results/test.png)

## Where it stops working

**Unfamiliar questions.** I trained on nine datasets and tested on the tenth, for each of the ten. The same setting still saved 67%, but lost 4.6 points of accuracy. That is no better than sending random shares of traffic to each model.

**It mostly recognises the benchmark.** A router told only which dataset a question came from gets about three quarters of the gain. Real traffic has no such label.

So the honest claim is narrow: a router like this works when its training questions look like your traffic.

## Three things that surprised me

**Random mixing is the baseline to beat.** Sending a random 40% of traffic to a cheaper model also saves money. A router only earns its place above that line.

**Semantic caching is riskier than it sounds.** To an embedding, "how do I enable dark mode" and "how do I disable dark mode" are nearly the same question. At a strict setting my cache caught 38% of rewordings and answered 5% of the lookalikes wrongly. I left it off.

**The worst bug looked like success.** I switched to a newer Gemini model that refuses the `temperature` setting. Every request that used it failed over to the small local model and came back with a normal 200. The fallback was doing its job, and hiding the problem.

## Then I pointed it at my own models

The benchmark's models aren't the ones behind my gateway. So I asked my two models 892 of the same questions, marked the answers and scored routers on 263 held-out ones.

| | Accuracy | Cost per 1,000 questions |
|---|---|---|
| Always the small local model | 33.1% | $0 |
| Always Gemini 3.5 Flash-Lite | 82.5% | $1.83 |
| Router trained on the benchmark's models | 63.5% | $1.09 |
| Router retrained on my models | 81.0% | $1.52 |

The benchmark-trained router lost 19 points. It had learned that the cheap model is good, because in the benchmark it was. Mine is a 3-billion-parameter model on a laptop.

Retraining fixed that, and shrank the saving to 17%, for 1.5 points of accuracy. All of that saving came from 13 long, expensive questions, so I wouldn't lean on the exact figure. When the cheap model is only right a third of the time, there isn't much for a router to save.

So 54% is what a router can do when the cheap model is strong. 17% is what mine does today.

## Keeping myself honest

The test questions were scored once, after I had committed which router to use. A test fails if that set of questions ever changes. On every push, CI scores the router again and fails if it is more than a point worse than the one on `main`.

The code, results and full caveats are on GitHub: https://github.com/ansh1508/llm-gateway
