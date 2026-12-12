"""Fail when the committed router routes worse than the one on main.

    python -m evals.router_gate --against <main checkout>/evals   # CI
    python -m evals.router_gate --write                           # needs data/; records the current router's numbers

Scores gateway/routing/router.npz on the frozen test split at the gateway's default quality. The test questions'
embeddings, scores and costs are committed (no question text), so this needs no benchmark download.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from gateway.routing.router import KNN, choose, lambda_for, load

HERE = Path(__file__).parent
TOLERANCE = 1.0  # points


def measure(router: KNN, meta: dict, questions) -> dict[str, float]:
    s, c, rows = questions["scores"], questions["costs"], np.arange(len(questions["scores"]))
    pick = choose(*router.predict(questions["emb"]), lambda_for(0.5, meta["lambdas"]["matches Best Single"]))
    best = int(questions["best_single"])
    return {"accuracy": round(float(s[rows, pick].mean()) * 100, 2),
            "cost_save": round(float(1 - c[rows, pick].mean() / c[:, best].mean()) * 100, 2)}


def drops(now: dict[str, float], main: dict[str, float]) -> list[str]:
    return [f"{k} fell from {main[k]} to {now[k]}" for k in main if now[k] < main[k] - TOLERANCE]


def write() -> None:
    from router_training.embed_queries import path_for
    from router_training.pool import BEST_SINGLE, POOL
    from router_training.splits import load_table

    q, scores, costs = load_table()
    test = (q["split"] == "test").to_numpy()
    np.savez_compressed(HERE / "router_test.npz", emb=np.load(path_for(64))[test], scores=scores.loc[test, POOL],
                        costs=costs.loc[test, POOL], best_single=POOL.index(BEST_SINGLE))
    with np.load(HERE / "router_test.npz") as questions:
        numbers = measure(*load(), questions)
    (HERE / "router_baseline.json").write_text(json.dumps(numbers) + "\n", encoding="utf-8", newline="\n")
    print("recorded", numbers)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--against", type=Path, default=HERE, help="folder with main's router_test.npz and baseline")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    if args.write:
        return write()
    with np.load(args.against / "router_test.npz") as questions:
        now = measure(*load(), questions)
    baseline = json.loads((args.against / "router_baseline.json").read_text(encoding="utf-8"))
    print(f"main: {baseline}\nnow:  {now}")
    if worse := drops(now, baseline):
        raise SystemExit("Router got worse: " + "; ".join(worse))


if __name__ == "__main__":
    main()
