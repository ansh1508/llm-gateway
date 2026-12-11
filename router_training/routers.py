"""Routers: each predicts every model's score and cost for a query; one shared rule then picks the model."""
import numpy as np
from sklearn.cluster import KMeans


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


class Cluster:
    """k-means on training questions; a model's predicted score and cost are its averages within the query's cluster."""

    def __init__(self, n: int):
        self.n = n

    def fit(self, emb: np.ndarray, scores: np.ndarray, costs: np.ndarray) -> "Cluster":
        km = KMeans(self.n, n_init=4, random_state=0).fit(emb)
        self.centers = km.cluster_centers_
        members = [km.labels_ == i for i in range(self.n)]
        self.scores = np.array([scores[m].mean(axis=0) for m in members])
        self.costs = np.array([costs[m].mean(axis=0) for m in members])
        return self

    def predict(self, emb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # Nearest centre by Euclidean distance, as k-means assigned them (|emb|^2 is the same for every centre).
        nearest = (2 * emb @ self.centers.T - (self.centers**2).sum(axis=1)).argmax(axis=1)
        return self.scores[nearest], self.costs[nearest]


def choose(pred_scores: np.ndarray, pred_costs: np.ndarray, lam: float) -> np.ndarray:
    """Index of the model maximising predicted score - lambda * predicted cost. lambda 0 = quality only."""
    return (pred_scores - lam * pred_costs).argmax(axis=1)
