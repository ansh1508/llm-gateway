"""Score routing policies and draw the quality-vs-cost chart.

    python -m router_training.evaluate      # writes results/validation.md and results/validation.png

Development results come from the validation split. The test split stays closed until the final method is chosen.
Accuracy and cost are averages over questions; "dataset avg" weights the ten datasets equally, as the paper does.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from router_training.pool import POOL, oracle  # noqa: E402
from router_training.splits import load_table  # noqa: E402

BEST_SINGLE = "gpt-5"  # highest average accuracy across datasets on training data (checked in main)
INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"


def mix_accuracy(cost: float, model_costs: np.ndarray, model_accs: np.ndarray) -> float:
    """Best expected accuracy from randomly mixing models at this average cost, ignoring the question."""
    cost = max(cost, model_costs.min())  # rounding can put "always cheap" a hair below the cheapest model
    best = max((a for c, a in zip(model_costs, model_accs, strict=True) if c <= cost), default=float("nan"))
    for i in np.flatnonzero(model_costs <= cost):
        for j in np.flatnonzero(model_costs > cost):
            share = (cost - model_costs[i]) / (model_costs[j] - model_costs[i])
            best = max(best, (1 - share) * model_accs[i] + share * model_accs[j])
    return best


def dataset_avg(scores: np.ndarray, datasets: pd.Series) -> float:
    return pd.Series(scores).groupby(datasets.to_numpy()).mean().mean()


def baselines(q: pd.DataFrame, scores: pd.DataFrame, costs: pd.DataFrame) -> list[dict]:
    names = {POOL[0]: "Always cheap", POOL[1]: "Always mid", POOL[2]: "Always strong"}
    rows = []
    for m in POOL:
        label = f"{names[m]} ({m})" + (" = Best Single" if m == BEST_SINGLE else "")
        rows.append({"method": label, "score": scores[m].to_numpy(), "cost": costs[m].to_numpy()})
    s, c = oracle(scores, costs)
    rows.append({"method": "Oracle (upper bound)", "score": s.to_numpy(), "cost": c.to_numpy()})
    return rows


def table(rows: list[dict], q: pd.DataFrame, scores: pd.DataFrame, costs: pd.DataFrame) -> str:
    model_costs, model_accs = costs[POOL].mean().to_numpy(), scores[POOL].mean().to_numpy()
    best_acc, best_cost = scores[BEST_SINGLE].mean(), costs[BEST_SINGLE].mean()
    oracle_acc = scores[POOL].max(axis=1).mean()
    lines = ["| method | accuracy % | dataset avg % | $ per 1k | cost vs Best Single | accuracy vs Best Single "
             "| vs random mix at same cost | gap to Oracle |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        acc, cost = r["score"].mean(), r["cost"].mean()
        mix = mix_accuracy(cost, model_costs, model_accs)
        lines.append(
            f"| {r['method']} | {acc:.1%} | {dataset_avg(r['score'], q['dataset']):.1%} | {cost * 1000:.2f} "
            f"| {cost / best_cost - 1:+.0%} | {(acc - best_acc) * 100:+.1f} | {(acc - mix) * 100:+.1f} "
            f"| {(oracle_acc - acc) * 100:.1f} |".replace("%", ""))
    return "\n".join(lines)


def chart(scores: pd.DataFrame, costs: pd.DataFrame, n: int, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5), dpi=160, facecolor=SURFACE)
    mc, ma = costs[POOL].mean().to_numpy(), scores[POOL].mean().to_numpy()
    xs = np.linspace(mc.min(), mc.max(), 200)
    ax.plot(xs * 1000, [mix_accuracy(x, mc, ma) * 100 for x in xs], color=MUTED, lw=1.5, ls=(0, (4, 2.7)),
            label="Random mix of models", zorder=2)
    s, c = oracle(scores, costs)
    points = [*zip(POOL, mc, ma, strict=True), ("Oracle (always picks right)", c.mean(), s.mean())]
    for name, x, y in points:
        is_oracle = name.startswith("Oracle")
        ax.scatter(x * 1000, y * 100, s=70, color=INK if is_oracle else MUTED, marker="D" if is_oracle else "o",
                   edgecolor=SURFACE, linewidth=2, zorder=4)
        right = x < mc.max() * 0.9
        ax.annotate(name + (" (Best Single)" if name == BEST_SINGLE else ""), (x * 1000, y * 100),
                    xytext=(8 if right else -4, -14), textcoords="offset points", color=INK, fontsize=9,
                    ha="left" if right else "right")
    ax.set_title(f"Quality vs cost on {n:,} validation questions", loc="left", color=INK, fontsize=12, pad=12)
    ax.set_xlabel("Cost per 1,000 questions, list price ($)", color=MUTED)
    ax.set_ylabel("Accuracy (%)", color=MUTED)
    ax.set_xlim(left=0)
    ax.margins(y=0.1)
    ax.grid(color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    ax.spines[:].set_visible(False)
    ax.legend(frameon=False, labelcolor=INK, loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    q, scores, costs = load_table()
    train, val = q["split"] == "train", q["split"] == "val"
    by_dataset = scores[train].groupby(q["dataset"]).mean().mean()
    assert by_dataset.drop("gpt-5-chat").idxmax() == BEST_SINGLE, "Best Single changed: update BEST_SINGLE"

    qv, sv, cv = q[val], scores.loc[val, POOL], costs.loc[val, POOL]
    report = ("# Validation results\n\n"
              f"{val.sum():,} validation questions. Not final: the test split is still closed.\n\n"
              + table(baselines(qv, sv, cv), qv, sv, cv) + "\n\n![quality vs cost](validation.png)\n")
    Path("results/validation.md").write_text(report, encoding="utf-8", newline="\n")
    chart(sv, cv, int(val.sum()), Path("results/validation.png"))
    print(report)


if __name__ == "__main__":
    main()
