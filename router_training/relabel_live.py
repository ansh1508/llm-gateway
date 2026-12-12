"""Ask the gateway's own models about 1,000 benchmark questions and mark the answers, to retrain the router on them.

    python -m router_training.relabel_live --limit 100    # start small, look at the spend, then raise it
    python -m router_training.relabel_live --check        # no gateway: compare the marking with the benchmark's scores

Needs a running gateway (GATEWAY_KEYS and any CHEAP_MODEL / STRONG_MODEL from .env) and the unpacked benchmark in data/.
Answers are appended to data/live_labels.jsonl as they arrive. Run it again to carry on: finished ones are skipped.
"""
import argparse
import json
import random
import re
import time
from fractions import Fraction
from pathlib import Path

import httpx
import litellm
from dotenv import load_dotenv

from router_training.load_bench import MAIN_SPLITS

ROOT, OUT = Path("data/llmrouterbench/bench-release"), Path("data/live_labels.jsonl")
CHOICE, MATHS = ("mmlupro", "gpqa"), ("aime", "livemathbench")  # markable without a judge or a test harness
TOTAL = 1000


def records(dataset: str, model: str = "qwen3-235b-a22b-2507") -> list[dict]:
    """One model's answers to a dataset; prompts and correct answers are the same for every model."""
    files = sorted(ROOT.rglob(f"{dataset}-{MAIN_SPLITS[dataset]}-{model}-2*.json"))
    return [{"dataset": dataset, **r} for r in json.loads(files[-1].read_text(encoding="utf-8"))["records"]]


def questions() -> list[dict]:
    """Every GPQA and maths question, topped up with MMLU-Pro, shuffled the same way every time."""
    rng = random.Random(0)
    small = [r for d in ("gpqa", *MATHS) for r in records(d)]
    sample = small + rng.sample(records("mmlupro"), TOTAL - len(small))
    rng.shuffle(sample)
    return sample


def boxed(text: str) -> str:
    """Contents of the last \\boxed{...}, which may hold nested braces."""
    start = text.rfind("\\boxed{")
    if start < 0:
        return ""
    depth, begin = 0, start + len("\\boxed")
    for i in range(begin, len(text)):
        depth += (text[i] == "{") - (text[i] == "}")
        if depth == 0:
            return text[begin + 1:i]
    return ""


def plain(answer: str) -> str | Fraction:
    """A maths answer without its LaTeX dressing; a number if it is one, so 1/2, \\frac{1}{2} and 0.5 are equal."""
    a = re.sub(r"\\left|\\right|\\[,;! ]|\\text\{[^}]*\}|\^\\circ|\^\{\\circ\}|[\s$]", "", answer)
    a = re.sub(r"\\[dt]?frac\{([^{}]+)\}\{([^{}]+)\}", r"\1/\2", a).rstrip(".")
    a = re.sub(r"^[a-zA-Z]=", "", a)
    try:
        return Fraction(a.replace(",", ""))
    except (ValueError, ZeroDivisionError):
        return a


def score(dataset: str, answer: str, truth: str) -> float:
    if dataset in MATHS:
        got = boxed(answer)
        return float(bool(got) and plain(got) == plain(truth))
    letters = re.findall(r"answer(?: is)?(?:\\boxed|\\text|\W)*([A-J])\b", answer, flags=re.IGNORECASE)
    return float(bool(letters) and letters[-1].upper() == truth.strip().upper())


def check() -> None:
    for dataset in (*CHOICE, *MATHS):
        for model in ("qwen3-235b-a22b-2507", "gemini-2.5-flash"):
            rows = [r for r in records(dataset, model) if isinstance(r["raw_output"], str)]
            pairs = [(score(dataset, r["raw_output"], str(r["ground_truth"])), r["score"]) for r in rows]
            print(f"{dataset:<14} {model:<22} same mark on {sum(a == b for a, b in pairs) / len(pairs):.1%} "
                  f"of {len(pairs)}; ours {sum(a for a, _ in pairs) / len(pairs):.1%}, "
                  f"benchmark {sum(b for _, b in pairs) / len(pairs):.1%}")


def ask(client: httpx.Client, name: str, model: str, prompt: str) -> dict | None:
    """The answer, or None if this model didn't give one (an error, or another model stood in for it)."""
    for wait in (5, 20, 60, 0):
        r = client.post("/v1/chat/completions", json={
            "model": name, "temperature": 0, "max_tokens": 1_000_000,  # the gateway lowers this to its own cap
            "messages": [{"role": "user", "content": prompt}]})
        if r.status_code in (400, 401, 422):
            raise SystemExit(f"{r.status_code}: {r.text}")
        if r.status_code == 200 and r.headers["X-Chosen-Model"] == model:
            return r.json()
        time.sleep(wait)
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        return check()
    load_dotenv()
    from gateway.auth import KEYS  # after load_dotenv: these read the environment
    from gateway.providers import MODELS

    done = set()
    if OUT.exists():
        done = {(r["dataset"], r["index"], r["model"]) for r in map(json.loads, OUT.read_text("utf-8").splitlines())}
    headers = {"Authorization": f"Bearer {next(iter(KEYS))}"}
    spent, failed, stopped = 0.0, dict.fromkeys(MODELS, 0), set()
    with httpx.Client(base_url=args.url, headers=headers, timeout=1800) as client, OUT.open("a", encoding="utf-8") as f:
        for q in questions()[:args.limit]:
            for name in MODELS.keys() - stopped:
                model = MODELS[name]["model"]
                if (q["dataset"], q["index"], model) in done:
                    continue
                body = ask(client, name, model, q["prompt"])
                failed[name] = 0 if body else failed[name] + 1
                if failed[name] == 3:  # almost always a free tier's daily quota
                    print(f"{name} ({model}) failed 3 times in a row: stopping it. Run again later to carry on.")
                    stopped.add(name)
                if not body:
                    continue
                choice, usage = body["choices"][0], body["usage"]
                tokens = usage["prompt_tokens"], usage["completion_tokens"]
                cost = sum(litellm.cost_per_token(model, *tokens))  # list price
                spent += cost
                text = choice["message"]["content"] or ""
                f.write(json.dumps({"dataset": q["dataset"], "index": q["index"], "model": model, "tier": name,
                                    "score": score(q["dataset"], text, str(q["ground_truth"])), "cost": cost,
                                    "completion_tokens": tokens[1], "cut_off": choice["finish_reason"] == "length",
                                    "answer": text}) + "\n")
                f.flush()
    print(f"list-price cost of this run: ${spent:.4f}; answers in {OUT}")


if __name__ == "__main__":
    main()
