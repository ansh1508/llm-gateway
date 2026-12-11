"""Routers: each predicts every model's score and cost for a query; one shared rule then picks the model."""
import numpy as np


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
