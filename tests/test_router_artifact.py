import numpy as np
import pandas as pd
import pytest

from gateway.routing import embed, router
from router_training.splits import KEY, load_splits


def test_committed_artifact_loads_and_routes():
    knn, meta = router.load()
    assert meta["models"] == ["cheap", "strong"]  # the gateway's own model names
    live = pd.read_csv("results/live_labels.csv").merge(load_splits(), on=KEY)
    assert knn.emb.shape == ((live["split"] == "train").sum(), 384)  # training questions only
    assert len(knn.scores) == len(knn.costs) == len(knn.emb)
    scores, costs = knn.predict(knn.emb[:50])
    cheapest = router.choose(scores, costs, 1e9)
    assert (cheapest == 0).all()
    spend = [costs[np.arange(50), router.choose(scores, costs, meta["lambdas"][p])].mean()
             for p in ("matches Best Single", "best accuracy")]
    assert spend[0] < spend[1]


def test_artifact_from_other_embedding_settings_is_refused(tmp_path, monkeypatch):
    knn = router.KNN(1).fit(np.eye(2, dtype=np.float32), np.eye(2), np.eye(2))
    path = tmp_path / "router.npz"
    router.save(knn, {"version": "t", "models": ["a", "b"], "lambdas": {}}, path)
    assert router.load(path)[1]["k"] == 1
    monkeypatch.setattr(embed, "MAX_TOKENS", 128)
    with pytest.raises(ValueError, match="rebuild"):
        router.load(path)
