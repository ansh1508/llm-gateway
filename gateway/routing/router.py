"""The kNN router and the rule that picks a model. Used by both router training and the live gateway."""
import json
from pathlib import Path

import numpy as np

from gateway.routing import embed

ARTIFACT = Path(__file__).with_name("router.npz")  # written by router_training.save_router


class KNN:
    """A model's predicted score and cost are its averages over the k most similar training questions."""

    def __init__(self, k: int):
        self.k = k

    def fit(self, emb: np.ndarray, scores: np.ndarray, costs: np.ndarray) -> "KNN":
        self.emb, self.scores, self.costs = emb, scores, costs
        return self

    def predict(self, emb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sim = emb @ self.emb.T
        near = np.argpartition(-sim, self.k, axis=1)[:, :self.k]
        return self.scores[near].mean(axis=1), self.costs[near].mean(axis=1)


def choose(pred_scores: np.ndarray, pred_costs: np.ndarray, lam: float) -> np.ndarray:
    """Index of the model maximising predicted score - lambda * predicted cost. lambda 0 = quality only."""
    return (pred_scores - lam * pred_costs).argmax(axis=1)


def embedding_settings() -> dict:
    return {"model": embed.MODEL, "revision": embed.REVISION, "max_tokens": embed.MAX_TOKENS}


def save(router: KNN, meta: dict, path: Path = ARTIFACT) -> None:
    """meta: version, models (in score column order) and lambdas. Full precision: float16 changed a few picks."""
    meta = {**meta, "k": router.k, "embedding": embedding_settings()}
    np.savez_compressed(path, emb=router.emb, scores=router.scores, costs=router.costs,
                        meta=json.dumps(meta))


def load(path: Path = ARTIFACT) -> tuple[KNN, dict]:
    with np.load(path) as f:
        meta = json.loads(str(f["meta"]))
        if meta["embedding"] != embedding_settings():  # vectors from different settings can't be compared
            raise ValueError(f"{path.name} was built with {meta['embedding']}, not {embedding_settings()}: rebuild it")
        return KNN(meta["k"]).fit(f["emb"], f["scores"], f["costs"]), meta
