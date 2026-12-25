"""Retrain the router on the live models' own answers and save the file the gateway loads.

    python -m router_training.train_live      # after relabel_live; needs data/

Writes gateway/routing/router.npz, evals/router_test.npz, evals/router_baseline.json, results/live.md and
results/live_labels.csv. k and lambda are cross-validated on the benchmark's own training split; the validation and
test questions are scored once, together, because 1,000 questions leave too few in each.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evals.router_gate import HERE, measure
from gateway.routing.router import KNN, choose, load, save
from router_training.embed_queries import path_for
from router_training.evaluate import ROUTERS, WINNER, mix_accuracy
from router_training.relabel_live import OUT
from router_training.splits import KEY, load_table
from router_training.tune import LAMBDAS, curve_quality, folds, operating_points, out_of_fold, sweep, training_data

TIERS = ["cheap", "strong"]
BENCH_TIER = np.array([0, 1, 1])  # benchmark pool -> live tier: Qwen3-235B is cheap, GPT-5 and Gemini 2.5 Pro strong


def labels(path: Path = OUT) -> pd.DataFrame:
    """One row per question that both live models answered; columns (score|cost, tier)."""
    d = pd.read_json(path, lines=True)
    models = d.groupby("tier")["model"].unique()
    assert (models.str.len() == 1).all(), f"labels mix models, so they describe neither: {models.to_dict()}"
    return d.pivot(index=KEY, columns="tier", values=["score", "cost"]).dropna()


def pick_k(emb, scores, costs, fold) -> int:
    """The k with the best cross-validated curve between always cheap and always strong."""
    low, high = costs.mean(axis=0)
    return max((10, 20, 40, 80, 160), key=lambda k: curve_quality(
        *sweep(*out_of_fold(lambda: KNN(k), emb, scores, costs, fold), scores, costs), low, high))


def settings(k: int, emb, scores, costs, fold) -> dict[str, float]:
    """Cross-validated lambdas. The default is the cheapest within 1 point of always strong, else the most accurate."""
    cost, acc = (x[1:] for x in sweep(*out_of_fold(lambda: KNN(k), emb, scores, costs, fold), scores, costs))
    lambdas = LAMBDAS[1:]  # not 0: X-Quality scales the default, so 0 would switch the dial off
    close = np.flatnonzero(acc >= scores[:, 1].mean() - 0.01)
    default = close[cost[close].argmin()] if len(close) else acc.argmax()
    return {"matches Best Single": float(lambdas[default]), "best accuracy": float(lambdas[acc.argmax()])}


def interval(router, strong, percent=False) -> str:
    """95% bootstrap interval of router - strong over questions (or of the relative saving)."""
    i = np.random.default_rng(0).integers(0, len(router), size=(2000, len(router)))
    a, b = router[i].mean(axis=1), strong[i].mean(axis=1)
    low, high = np.percentile(100 * (1 - a / b if percent else a - b), [2.5, 97.5])
    return f"{low:.0f}% to {high:.0f}%" if percent else f"{low:+.1f} to {high:+.1f}"


def main() -> None:
    live = labels()
    q, _, _ = load_table()
    row = pd.Series(q.index, index=pd.MultiIndex.from_frame(q[KEY])).loc[live.index].to_numpy()
    emb = np.load(path_for(64))[row]
    scores, costs = live["score"][TIERS].to_numpy(float), live["cost"][TIERS].to_numpy(float)
    train = (q["split"][row] == "train").to_numpy()
    data = emb[train], scores[train], costs[train], folds(q["query"][row][train])

    k = pick_k(*data)
    lambdas = settings(k, *data)
    save(KNN(k).fit(*data[:3]), {"version": f"live-knn{k}", "models": TIERS, "lambdas": lambdas})

    # The routers being compared, on questions neither was trained on.
    s, c, n = scores[~train], costs[~train], np.arange((~train).sum())
    router, _ = load()
    bench_data = training_data()
    make = ROUTERS[WINNER][0]
    bench = make().fit(*bench_data[:3])
    bench_lam = operating_points(make, *bench_data)["matches Best Single"]
    picks = {"Always cheap": np.zeros_like(n), "Always strong": np.ones_like(n),
             "Benchmark-trained router": BENCH_TIER[choose(*bench.predict(emb[~train]), bench_lam)],
             **{f"Live-trained router, {'default setting' if 'matches' in p else p}":
                choose(*router.predict(emb[~train]), lam) for p, lam in lambdas.items()},
             "Oracle (always picks right)": (s[:, 1] > s[:, 0]).astype(int)}
    lines = ["| method | accuracy % | $ per 1k | sent to cheap | accuracy vs strong (95%) | saving vs strong (95%) "
             "| vs random mix at same cost |", "|---|---|---|---|---|---|---|"]
    for name, pick in picks.items():
        ps, pc = s[n, pick], c[n, pick]
        mix = mix_accuracy(pc.mean(), c.mean(axis=0), s.mean(axis=0))
        lines.append(f"| {name} | {ps.mean() * 100:.1f} | {pc.mean() * 1000:.2f} | {(pick == 0).mean():.0%} "
                     f"| {interval(ps, s[:, 1])} | {interval(pc, c[:, 1], percent=True)} "
                     f"| {(ps.mean() - mix) * 100:+.1f} |")
    by = live["score"].groupby("dataset")
    per_dataset = ["| dataset | questions | cheap % | strong % |", "|---|---|---|---|",
                   *(f"| {d} | {len(g)} | {g['cheap'].mean() * 100:.1f} | {g['strong'].mean() * 100:.1f} |"
                     for d, g in by)]
    report = (f"# Live-model results\n\n{len(live):,} benchmark questions answered by the gateway's own models: "
              f"{train.sum()} to train on, {len(n)} held out. k = {k} and lambda were cross-validated on the training "
              "questions; the held-out ones were scored once. The default setting is the cheapest within 1 point of "
              "`strong` in cross-validation.\n\n" + "\n".join(lines)
              + "\n\n## Both models on all questions\n\n" + "\n".join(per_dataset) + "\n")
    Path("results/live.md").write_text(report, encoding="utf-8", newline="\n")
    flat = live.set_axis([f"{tier}_{kind}" for kind, tier in live.columns], axis=1).reset_index()
    flat.to_csv("results/live_labels.csv", index=False, lineterminator="\n")

    np.savez_compressed(HERE / "router_test.npz", emb=emb[~train], scores=s, costs=c, best_single=1)
    with np.load(HERE / "router_test.npz") as questions:
        numbers = measure(*load(), questions)
    (HERE / "router_baseline.json").write_text(json.dumps(numbers) + "\n", encoding="utf-8", newline="\n")
    print(report, numbers, lambdas)


if __name__ == "__main__":
    main()
