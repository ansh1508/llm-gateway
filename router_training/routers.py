"""Routers: each predicts every model's score and cost for a query; one shared rule then picks the model."""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression, Ridge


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


class Logistic:
    """One classifier per model for P(correct) from the embedding, and a ridge regression for each model's cost."""

    def __init__(self, score_alpha: float, cost_alpha: float):  # regularisation: larger = smoother
        self.score_alpha, self.cost_alpha = score_alpha, cost_alpha

    def fit(self, emb: np.ndarray, scores: np.ndarray, costs: np.ndarray) -> "Logistic":
        # A score of 0.5 (an ArenaHard tie) counts as half a right answer and half a wrong one.
        twice, label = np.concatenate([emb, emb]), np.repeat([1, 0], len(emb))
        self.models = []
        for s in scores.T:
            weight = np.concatenate([s, 1 - s])
            used = weight > 0
            model = LogisticRegression(alpha=self.score_alpha, max_iter=1000)
            self.models.append(model.fit(twice[used], label[used], weight[used]))
        self.cost = Ridge(self.cost_alpha).fit(emb, costs)
        return self

    def predict(self, emb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        scores = np.column_stack([m.predict_proba(emb)[:, 1] for m in self.models])
        return scores, self.cost.predict(emb).clip(0)  # a straight line can go below zero; a cost can't


def choose(pred_scores: np.ndarray, pred_costs: np.ndarray, lam: float) -> np.ndarray:
    """Index of the model maximising predicted score - lambda * predicted cost. lambda 0 = quality only."""
    return (pred_scores - lam * pred_costs).argmax(axis=1)
