"""Choose the router's model pool from TRAINING questions only. Writes results/pool.md.

    python -m router_training.pool
"""
from itertools import combinations
from pathlib import Path

import pandas as pd

from router_training.splits import load_table

# Chosen from results/pool.md: cheap, mid, strong.
POOL = ["qwen3-235b-a22b-2507", "gpt-5", "gemini-2.5-pro"]
BEST_SINGLE = "gpt-5"  # highest average accuracy across datasets on training data (evaluate.py checks this)


def oracle(scores: pd.DataFrame, costs: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Per question: the best score any model got, and the cost of the cheapest model that got it."""
    best = scores.max(axis=1)
    return best, costs.where(scores.eq(best, axis=0)).min(axis=1)


def main() -> None:
    q, scores, costs = load_table()
    train = q["split"] == "train"
    # gpt-5-chat has no tau2 answers, so it can't be a candidate for every question.
    scores, costs = scores[train].dropna(axis=1), costs[train]
    costs = costs[scores.columns]

    models = pd.DataFrame({"accuracy %": scores.mean() * 100, "$ per 1k": costs.mean() * 1000}).sort_values("$ per 1k")
    models["beaten by a cheaper model"] = models["accuracy %"] < models["accuracy %"].cummax()
    pools = []
    for size in (2, 3):
        for names in combinations(models.index, size):
            s, c = oracle(scores[list(names)], costs[list(names)])
            pools.append((size, " + ".join(names), s.mean() * 100, c.mean() * 1000))
    pools = pd.DataFrame(pools, columns=["size", "pool", "oracle accuracy %", "oracle $ per 1k"])

    lines = ["# Model pool", "", f"From the {train.sum():,} training questions only (validation and test untouched).",
             "", "| model | accuracy % | $ per 1k | beaten by a cheaper model |", "|---|---|---|---|"]
    lines += [f"| {m} | {r.iloc[0]:.2f} | {r.iloc[1]:.2f} | {"yes" if r.iloc[2] else "no"} |"
              for m, r in models.iterrows()]
    for size, g in pools.groupby("size"):
        lines += ["", f"Best pools of {size} by oracle accuracy (a router that always picks right):", "",
                  "| pool | oracle accuracy % | oracle $ per 1k |", "|---|---|---|"]
        lines += [f"| {r.iloc[1]} | {r.iloc[2]:.2f} | {r.iloc[3]:.2f} |"
                  for _, r in g.nlargest(5, "oracle accuracy %").iterrows()]
    out = Path("results/pool.md")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
