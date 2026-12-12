"""Test routers on kinds of questions they never saw: train on nine datasets, route the tenth, for each dataset.

    python -m router_training.leave_one_out      # writes results/leave_one_dataset_out.md

Uses training and validation questions only; the test split stays closed. Lambda is cross-validated on the nine
training datasets, so nothing about the held-out one is used.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from router_training.embed_queries import path_for
from router_training.evaluate import ROUTERS, by_dataset, table, vs_best_single
from router_training.pool import BEST_SINGLE, POOL
from router_training.routers import choose
from router_training.splits import leave_one_dataset_out, load_table
from router_training.tune import curve_quality, folds, operating_points, sweep


def without_copies(queries: pd.Series, train: pd.Series, held: pd.Series) -> np.ndarray:
    """Training mask minus questions whose text also appears in the held-out dataset."""
    text = queries.str.lower().str.split().str.join(" ")
    return (train & ~text.isin(set(text[held]))).to_numpy()


def cost_by_dataset(rows: list[dict], q: pd.DataFrame, costs: pd.DataFrame) -> str:
    rows = [r for r in rows if "matches" in r["method"]]
    cols = {BEST_SINGLE: costs[BEST_SINGLE].to_numpy(), **{r["method"].split(",")[0]: r["cost"] for r in rows}}
    mean = pd.DataFrame(cols).groupby(q["dataset"].to_numpy()).mean() * 1000
    lines = [f"| dataset | {BEST_SINGLE} $ per 1k | " + " | ".join(f"{c} $ per 1k" for c in mean.columns[1:]) + " |",
             "|" + "---|" * (len(mean.columns) + 1)]
    lines += [f"| {d} | " + " | ".join(f"{v:.2f}" for v in r) + " |" for d, r in mean.iterrows()]
    return "\n".join(lines)


def main() -> None:
    q, scores, costs = load_table()
    seen = (q["split"] != "test").to_numpy()
    q, emb = q[seen].reset_index(drop=True), np.load(path_for(64))[seen]
    scores, costs = (x.loc[seen, POOL].reset_index(drop=True) for x in (scores, costs))
    s, c, fold = scores.to_numpy(), costs.to_numpy(), folds(q["query"])

    rows, curves = [], []
    best = POOL.index(BEST_SINGLE)
    low, high = c[:, 0].mean(), c[:, best].mean()
    for name, (make, _) in ROUTERS.items():
        ps, pc = np.zeros_like(s), np.zeros_like(c)
        picks = {p: np.zeros(len(q), dtype=int) for p in ("matches Best Single", "best accuracy")}
        for dataset, train, held in leave_one_dataset_out(q):
            train, held = without_copies(q["query"], train, held), held.to_numpy()
            data = emb[train], s[train], c[train]
            ps[held], pc[held] = make().fit(*data).predict(emb[held])
            lams = operating_points(make, *data, fold[train])
            print(name, dataset, {k: round(float(v), 2) for k, v in lams.items()}, flush=True)
            for point, lam in lams.items():
                picks[point][held] = choose(ps[held], pc[held], lam)
        idx = np.arange(len(q))
        rows += [{"method": f"{name}, {point}", "score": s[idx, p], "cost": c[idx, p]} for point, p in picks.items()]
        curves.append(f"| {name} | {curve_quality(*sweep(ps, pc, s, c), low, high) * 100:.1f} |")

    single = {"method": f"Always {BEST_SINGLE} = Best Single", "score": s[:, best], "cost": c[:, best]}
    mix = (s[:, 0].mean() + s[:, best].mean()) / 2
    report = ("# Leave-one-dataset-out results\n\n"
              f"{len(q):,} training and validation questions. Each dataset is routed by a router trained on the other "
              "nine, with lambda picked on those nine. The test split is not used.\n\n"
              + table([single, *rows], q, scores, costs)
              + "\n\n95% intervals against Best Single on the same questions:\n\n"
              + "\n".join(vs_best_single(r, scores, costs) for r in rows)
              + "\n\n## Accuracy along the whole curve\n\n| router | average accuracy % |\n|---|---|\n"
              + f"| Random mix | {mix * 100:.1f} |\n" + "\n".join(curves)
              + "\n\n## Accuracy on each unseen dataset, at the matching setting\n\n" + by_dataset(rows, q, scores)
              + "\n\n## Cost on each unseen dataset, at the matching setting\n\n" + cost_by_dataset(rows, q, costs)
              + "\n")
    Path("results/leave_one_dataset_out.md").write_text(report, encoding="utf-8", newline="\n")
    print(report)


if __name__ == "__main__":
    main()
