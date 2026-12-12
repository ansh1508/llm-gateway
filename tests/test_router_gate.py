import json

import numpy as np

from evals.router_gate import HERE, drops, measure
from gateway.routing.router import KNN, load


def test_gate_passes_the_committed_router_and_fails_a_broken_one():
    baseline = json.loads((HERE / "router_baseline.json").read_text())
    router, meta = load()
    with np.load(HERE / "router_test.npz") as questions:
        assert drops(measure(router, meta, questions), baseline) == []
        shuffled = np.random.default_rng(0).permutation(len(router.emb))
        broken = KNN(router.k).fit(router.emb[shuffled], router.scores, router.costs)
        assert drops(measure(broken, meta, questions), baseline)
