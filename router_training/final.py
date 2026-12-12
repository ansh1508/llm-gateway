"""Score the chosen router (evaluate.WINNER) on the test split. Writes results/test.md and results/test.png.

    python -m router_training.final --split val     # rehearsal: prints only
    python -m router_training.final --split test    # the real thing; change nothing after seeing it

The router is fitted, and its lambdas picked, on training data only.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from router_training.embed_queries import path_for
from router_training.evaluate import (
    ROUTERS,
    WINNER,
    baselines,
    by_dataset,
    chart,
    curve_table,
    dataset_avg,
    mix_accuracy,
    run_routers,
)
from router_training.pool import BEST_SINGLE, POOL
from router_training.routers import choose
from router_training.splits import load_table
from router_training.tune import LAMBDAS, training_data

# arXiv 2601.07206v1, Table 12 (average accuracy %) and Table 13 (total cost $). Best Single there is GPT-5.
# Each router: its best accuracy, and its cheapest cost at or above GPT-5's accuracy (None if it never gets there).
PAPER_BEST = (65.96, 125.60)
PAPER = {
    "Avengers-Pro": (68.58, 87.34),
    "GraphRouter (PF)": (67.79, 150.32), "RouteLLM": (67.67, 111.26), "FrugalGPT": (59.71, None),
    "HybridLLM": (57.56, None), "OpenRouter": (49.67, None),
}


def final_table(rows: list[dict], q: pd.DataFrame, scores: pd.DataFrame, costs: pd.DataFrame) -> str:
    """CostSave and PerfGain are relative to Best Single, with 95% bootstrap intervals over questions."""
    s, c = scores[BEST_SINGLE].to_numpy(), costs[BEST_SINGLE].to_numpy()
    oracle_acc = scores.max(axis=1).mean()
    mc, ma = costs.mean().to_numpy(), scores.mean().to_numpy()
    i = np.random.default_rng(0).integers(0, len(s), size=(2000, len(s)))

    def interval(x: np.ndarray, base: np.ndarray, sign: int) -> str:
        boot = sign * (x[i].mean(axis=1) / base[i].mean(axis=1) - 1) * 100
        low, high = np.percentile(boot, [2.5, 97.5])
        return f"{sign * (x.mean() / base.mean() - 1) * 100:+.1f} ({low:+.1f} to {high:+.1f})"

    lines = ["| method | accuracy % | dataset avg % | $ per 1k | CostSave % (95% interval) | PerfGain % (95% interval) "
             "| points above random mix | gap to Oracle, points |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        acc, cost, same = r["score"].mean(), r["cost"].mean(), BEST_SINGLE in r["method"]
        save, gain = ("0", "0") if same else (interval(r["cost"], c, -1), interval(r["score"], s, 1))
        lines.append(f"| {r['method']} | {acc * 100:.1f} | {dataset_avg(r['score'], q['dataset']) * 100:.1f} "
                     f"| {cost * 1000:.2f} | {save} | {gain} | {(acc - mix_accuracy(cost, mc, ma)) * 100:+.1f} "
                     f"| {(oracle_acc - acc) * 100:.1f} |")
    return "\n".join(lines)


def paper_style(ps, pc, q: pd.DataFrame, scores: pd.DataFrame, costs: pd.DataFrame) -> tuple[float, float | None]:
    """(PerfGain, CostSave) the paper's way: datasets weigh equally and lambda is picked in hindsight on this split."""
    s, c, idx = scores.to_numpy(), costs.to_numpy(), np.arange(len(scores))
    picks = [choose(ps, pc, lam) for lam in LAMBDAS]
    acc = np.array([dataset_avg(s[idx, p], q["dataset"]) for p in picks])
    cost = np.array([c[idx, p].mean() for p in picks])
    target = dataset_avg(scores[BEST_SINGLE].to_numpy(), q["dataset"])
    matching = cost[acc >= target]
    save = 1 - matching.min() / costs[BEST_SINGLE].mean() if len(matching) else None
    return acc.max() / target - 1, save


def paper_table(gain: float, save: float | None) -> str:
    def pct(x: float | None) -> str:
        return "N/A" if x is None else f"{x * 100:+.1f}"

    lines = ["| router | PerfGain % | CostSave % |", "|---|---|---|",
             f"| **{WINNER} (this project, 3 models)** | {pct(gain)} | {pct(save)} |"]
    for name, (acc, cost) in PAPER.items():
        lines.append(f"| {name} | {pct(acc / PAPER_BEST[0] - 1)} "
                     f"| {pct(1 - cost / PAPER_BEST[1] if cost else None)} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], required=True)
    split = ap.parse_args().split
    q, scores, costs = load_table()
    train, held = q["split"] == "train", q["split"] == split
    qh, sh, ch = q[held], scores.loc[held, POOL], costs.loc[held, POOL]
    emb = np.load(path_for(64))[held]
    rows, curves = run_routers(emb, sh, ch, (WINNER,))
    ps, pc = ROUTERS[WINNER][0]().fit(*training_data()[:3]).predict(emb)
    report = (f"# Final results: {WINNER} router on the {split} split\n\n"
              f"{held.sum():,} questions. The router and both its settings were fixed on training data, and the choice "
              "of router was committed, before this split was scored.\n\n"
              + final_table(baselines(qh, sh, ch) + rows, qh, sh, ch)
              + f"\n\nCostSave and PerfGain compare with always using {BEST_SINGLE}, as relative changes.\n\n"
              f"![quality vs cost]({split}.png)\n\n## Where the matching setting wins and loses\n\n"
              + by_dataset(rows, qh, sh)
              + "\n\n## How much is just recognising the benchmark\n\n"
              + curve_table(q["dataset"][train], qh["dataset"], sh, ch, curves)
              + "\n\n## Next to the paper's published routers\n\n"
              "Scored the paper's way: the ten datasets weigh equally, and each router's setting is picked in "
              "hindsight on the scored questions. That flatters every row, so these are not the headline numbers.\n\n"
              "This project's CostSave here is unstable: the same sum on validation questions gave 14%, not 54%. Small "
              "datasets (4 AIME and 13 LiveMathBench test questions) each carry a tenth of the weight.\n\n"
              + paper_table(*paper_style(ps, pc, qh, sh, ch))
              + "\n\nN/A: never reaches GPT-5's accuracy. Paper rows are worked out from Tables 12 and 13 of "
              "[arXiv 2601.07206](https://arxiv.org/abs/2601.07206); its text quotes a best CostSave of 31.7%. "
              "**Not a like-for-like ranking:** the paper averages five random 30% test splits, has 13 candidates "
              "(RouteLLM, HybridLLM and FrugalGPT use two), and uses a much larger embedding model. This project uses "
              "one 15% split and three models picked on its training data.\n")
    print(report)
    if split == "test":
        Path("results/test.md").write_text(report, encoding="utf-8", newline="\n")
        chart(sh, ch, rows, curves, Path("results/test.png"), "test")


if __name__ == "__main__":
    main()
