import numpy as np

from gateway.routing.router import KNN, choose
from router_training.routers import Cluster, Logistic
from router_training.tune import folds

# Two kinds of question: along x the cheap model is right, along y only the strong one is.
EMB = np.array([[1, 0], [0.99, 0.14], [0, 1], [0.14, 0.99]], dtype=np.float32)
SCORES = np.array([[1, 1], [1, 1], [0, 1], [0, 1]], dtype=float)
COSTS = np.array([[1, 10], [1, 10], [1, 10], [1, 10]], dtype=float)


def test_knn_sends_each_kind_of_question_to_the_right_model():
    ps, pc = KNN(2).fit(EMB, SCORES, COSTS).predict(EMB[[0, 2]])
    assert ps.tolist() == [[1, 1], [0, 1]] and pc.tolist() == [[1, 10], [1, 10]]
    assert choose(ps, pc, lam=0.01).tolist() == [0, 1]


def test_large_lambda_always_picks_the_cheapest():
    ps, pc = KNN(2).fit(EMB, SCORES, COSTS).predict(EMB)
    assert choose(ps, pc, lam=1e4).tolist() == [0, 0, 0, 0]


def test_copies_of_a_question_share_a_fold():
    assert len(set(folds(["Same question?", " same  QUESTION? ", "same question?"]))) == 1


def test_cluster_learns_one_table_per_kind_of_question():
    router = Cluster(2).fit(EMB, SCORES, COSTS)
    ps, pc = router.predict(EMB)
    assert ps.tolist() == SCORES.tolist() and pc.tolist() == COSTS.tolist()
    assert choose(ps, pc, lam=0.01).tolist() == [0, 0, 1, 1]


def test_logistic_learns_scores_and_costs_per_question():
    costs = np.array([[1, 10], [1, 10], [1, 50], [1, 50]], dtype=float)
    ps, pc = Logistic(0.01, 0.01).fit(EMB, np.array([[1, 0], [1, 0], [0, 1], [0, 1]]), costs).predict(EMB)
    assert choose(ps, pc, lam=0).tolist() == [0, 0, 1, 1]
    assert pc[0, 1] < 15 and pc[2, 1] > 45


def test_logistic_counts_a_tie_as_half_right():
    ps, _ = Logistic(1, 1).fit(EMB, np.full((4, 2), 0.5), COSTS).predict(EMB)
    assert np.allclose(ps, 0.5, atol=1e-3)
