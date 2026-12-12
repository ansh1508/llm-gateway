"""Cross-validate router settings inside the training split (validation and test untouched).

    python -m router_training.tune
"""
import hashlib
from collections.abc import Callable

import numpy as np
import pandas as pd

from gateway.routing.router import KNN, choose
from router_training.embed_queries import path_for
from router_training.pool import BEST_SINGLE, POOL
from router_training.routers import Cluster, Logistic
from router_training.splits import load_table

LAMBDAS = np.concatenate([[0], np.geomspace(0.01, 1e4, 300)])  # score per dollar; the last always picks the cheapest


def folds(queries: pd.Series, n: int = 5) -> np.ndarray:
    """Fold per question, from its text, so copies of a question never sit in both sides of a fold."""
    return np.array([hashlib.sha256(" ".join(q.lower().split()).encode()).digest()[-1] % n for q in queries])


def out_of_fold(make: Callable, emb, scores, costs, fold) -> tuple[np.ndarray, np.ndarray]:
    """Predictions for every training question from a router that never saw it."""
    ps, pc = np.zeros_like(scores), np.zeros_like(costs)
    for f in np.unique(fold):
        held = fold == f
        ps[held], pc[held] = make().fit(emb[~held], scores[~held], costs[~held]).predict(emb[held])
    return ps, pc


def sweep(ps, pc, scores, costs) -> tuple[np.ndarray, np.ndarray]:
    """(average cost, accuracy) for every lambda."""
    rows = np.arange(len(ps))
    picks = [choose(ps, pc, lam) for lam in LAMBDAS]
    return np.array([costs[rows, p].mean() for p in picks]), np.array([scores[rows, p].mean() for p in picks])


def curve_quality(cost, acc, low: float, high: float) -> float:
    """Average accuracy along the curve between two budgets: one number to compare whole curves by."""
    order = np.argsort(cost)
    return np.interp(np.linspace(low, high, 50), cost[order], np.maximum.accumulate(acc[order])).mean()


def training_data():
    q, scores, costs = load_table()
    train = (q["split"] == "train").to_numpy()
    emb = np.load(path_for(64))
    return emb[train], scores.loc[train, POOL].to_numpy(), costs.loc[train, POOL].to_numpy(), folds(q["query"][train])


CANDIDATES = {
    **{f"kNN k={k}": (lambda k=k: KNN(k)) for k in (10, 20, 40, 80, 160, 320)},
    **{f"cluster n={n}": (lambda n=n: Cluster(n)) for n in (5, 10, 20, 40, 60, 100, 200)},
    **{f"logistic {a}, cost {b}": (lambda a=a, b=b: Logistic(a, b))
       for a in (0.3, 1, 3, 10) for b in (1, 10, 30, 100, 300)},
}


def operating_points(make: Callable, emb, scores, costs, fold) -> dict[str, float]:
    """Lambdas picked by cross-validation: the cheapest that matches Best Single, and the most accurate."""
    cost, acc = sweep(*out_of_fold(make, emb, scores, costs, fold), scores, costs)
    target = scores[:, POOL.index(BEST_SINGLE)].mean()
    matching = np.flatnonzero(acc >= target)
    points = {"best accuracy": LAMBDAS[acc.argmax()]}
    if len(matching):  # a router may never reach Best Single
        points = {"matches Best Single": LAMBDAS[matching[cost[matching].argmin()]], **points}
    return points


def main() -> None:
    emb, scores, costs, fold = training_data()
    best = POOL.index(BEST_SINGLE)
    low, high = costs[:, 0].mean(), costs[:, best].mean()
    print(f"{'router':<22} {'curve quality %':>15} {'same, flat costs':>17} {'best accuracy %':>16}")
    for name, make in CANDIDATES.items():
        ps, pc = out_of_fold(make, emb, scores, costs, fold)
        c, a = sweep(ps, pc, scores, costs)
        cf, af = sweep(ps, np.broadcast_to(costs.mean(axis=0), pc.shape), scores, costs)
        quality, flat = curve_quality(c, a, low, high), curve_quality(cf, af, low, high)
        print(f"{name:<22} {quality:>15.2%} {flat:>17.2%} {a.max():>16.2%}")


if __name__ == "__main__":
    main()
