"""Score routing policies and draw the quality-vs-cost chart.

    python -m router_training.evaluate      # writes results/validation.md and results/validation.png

Development results come from the validation split. The winner's test results come from router_training.final.
Accuracy and cost are averages over questions; "dataset avg" weights the ten datasets equally, as the paper does.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from gateway.routing.router import KNN, choose  # noqa: E402
from router_training.embed_queries import path_for  # noqa: E402
from router_training.pool import BEST_SINGLE, POOL, oracle  # noqa: E402
from router_training.routers import Cluster, Logistic  # noqa: E402
from router_training.splits import load_table  # noqa: E402
from router_training.tune import curve_quality, operating_points, sweep, training_data  # noqa: E402

# Settings chosen by cross-validation on training data (router_training.tune). Colours stay with their router.
ROUTERS = {"kNN": (lambda: KNN(80), "#257de0"), "Cluster": (lambda: Cluster(60), "#f47230"),
           "Logistic": (lambda: Logistic(3, 10), "#00b894")}
# Level with the others on validation, and the best on unseen datasets (results/leave_one_dataset_out.md).
WINNER = "kNN"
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


def vs_best_single(row: dict, scores: pd.DataFrame, costs: pd.DataFrame) -> str:
    """95% bootstrap intervals over questions, pairing the router with Best Single on the same questions."""
    n, rng = len(scores), np.random.default_rng(0)
    i = rng.integers(0, n, size=(2000, n))
    gain = (row["score"] - scores[BEST_SINGLE].to_numpy())[i].mean(axis=1) * 100
    saving = (1 - row["cost"][i].mean(axis=1) / costs[BEST_SINGLE].to_numpy()[i].mean(axis=1)) * 100
    (a, b), (c, d) = np.percentile(gain, [2.5, 97.5]), np.percentile(saving, [2.5, 97.5])
    return f"- **{row['method']}:** accuracy {a:+.1f} to {b:+.1f} points, cost saving {c:.0f}% to {d:.0f}%"


def run_routers(emb: np.ndarray, scores: pd.DataFrame, costs: pd.DataFrame,
                names: tuple = tuple(ROUTERS)) -> tuple[list[dict], dict]:
    """Table rows at the cross-validated lambdas, and the full curve of every router."""
    s, c, idx = scores.to_numpy(), costs.to_numpy(), np.arange(len(scores))
    rows, curves = [], {}
    train = training_data()
    for name in names:
        make = ROUTERS[name][0]
        ps, pc = make().fit(*train[:3]).predict(emb)
        curves[name] = sweep(ps, pc, s, c)
        for point, lam in operating_points(make, *train).items():
            pick = choose(ps, pc, lam)
            rows.append({"method": f"{name}, {point}", "score": s[idx, pick], "cost": c[idx, pick]})
    return rows, curves


def by_dataset(rows: list[dict], q: pd.DataFrame, scores: pd.DataFrame) -> str:
    """Accuracy change against Best Single per dataset: an equal average can hide big wins and losses."""
    rows = [r for r in rows if "matches" in r["method"]]
    d = q["dataset"].to_numpy()
    cols = {BEST_SINGLE: scores[BEST_SINGLE].to_numpy(), **{r["method"].split(",")[0]: r["score"] for r in rows}}
    acc = pd.DataFrame(cols).groupby(d).mean() * 100
    header = " | ".join(f"{c} change" for c in acc.columns[1:])
    lines = [f"| dataset | questions | {BEST_SINGLE} % | {header} |",
             "|" + "---|" * (len(acc.columns) + 2)]
    for name, r in acc.iterrows():
        changes = " | ".join(f"{v - r.iloc[0]:+.1f}" for v in r.iloc[1:])
        lines.append(f"| {name} | {(d == name).sum()} | {r.iloc[0]:.1f} | {changes} |")
    return "\n".join(lines)


def curve_table(q_train: pd.Series, q_eval: pd.Series, scores: pd.DataFrame, costs: pd.DataFrame, curves: dict) -> str:
    """Average accuracy between the cheap model's cost and Best Single's, plus a router that only knows the dataset."""
    s, c = scores.to_numpy(), costs.to_numpy()
    _, ts, tc, _ = training_data()
    ds, dc = (pd.DataFrame(x).groupby(q_train.to_numpy()).mean().loc[q_eval].to_numpy() for x in (ts, tc))
    best = POOL.index(BEST_SINGLE)
    low, high = c[:, 0].mean(), c[:, best].mean()
    mix = (s[:, 0].mean() + s[:, best].mean()) / 2
    lines = ["| router | average accuracy % along the curve |", "|---|---|", f"| Random mix | {mix * 100:.1f} |"]
    for name, curve in {"Told only the dataset name": sweep(ds, dc, s, c), **curves}.items():
        lines.append(f"| {name} | {curve_quality(*curve, low, high) * 100:.1f} |")
    return "\n".join(lines)


def chart(scores: pd.DataFrame, costs: pd.DataFrame, rows: list[dict], curves: dict, out: Path,
          split: str = "validation") -> None:
    fig, ax = plt.subplots(figsize=(8, 5), dpi=160, facecolor=SURFACE)
    mc, ma = costs[POOL].mean().to_numpy(), scores[POOL].mean().to_numpy()
    xs = np.linspace(mc.min(), mc.max(), 200)
    ax.plot(xs * 1000, [mix_accuracy(x, mc, ma) * 100 for x in xs], color=MUTED, lw=1.5, ls=(0, (4, 2.7)),
            label="Random mix of models", zorder=2)
    for name, (cost, acc) in curves.items():
        color = ROUTERS[name][1]
        ax.plot(cost * 1000, acc * 100, color=color, lw=2, label=f"{name} router", zorder=3, solid_capstyle="round")
        for r in (r for r in rows if r["method"].startswith(f"{name},")):
            ax.scatter(r["cost"].mean() * 1000, r["score"].mean() * 100, s=70, color=color, edgecolor=SURFACE,
                       linewidth=2, zorder=5)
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
    ax.set_title(f"Quality vs cost on {len(scores):,} {split} questions", loc="left", color=INK, fontsize=12, pad=12)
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
    train_avg = scores[train].groupby(q["dataset"]).mean().mean()
    assert train_avg.drop("gpt-5-chat").idxmax() == BEST_SINGLE, "Best Single changed: update BEST_SINGLE"

    qv, sv, cv = q[val], scores.loc[val, POOL], costs.loc[val, POOL]
    rows, curves = run_routers(np.load(path_for(64))[val], sv, cv)
    report = ("# Validation results\n\n"
              f"{val.sum():,} validation questions, used to compare routers. Final numbers: [test.md](test.md).\n\n"
              + table(baselines(qv, sv, cv) + rows, qv, sv, cv)
              + "\n\n95% intervals against Best Single on the same questions:\n\n"
              + "\n".join(vs_best_single(r, sv, cv) for r in rows)
              + "\n\n![quality vs cost](validation.png)\n\n"
              "Dots on a router's curve are the two settings in the table, both picked on training data.\n\n"
              "## Where the matching setting wins and loses\n\n" + by_dataset(rows, qv, sv)
              + "\n\n## How much is just recognising the benchmark\n\n"
              + curve_table(q["dataset"][train], qv["dataset"], sv, cv, curves) + "\n")
    Path("results/validation.md").write_text(report, encoding="utf-8", newline="\n")
    chart(sv, cv, rows, curves, Path("results/validation.png"))
    print(report)


if __name__ == "__main__":
    main()
