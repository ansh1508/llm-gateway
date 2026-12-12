import numpy as np
import pandas as pd

from router_training.final import paper_style
from router_training.pool import POOL


def test_paper_style_weighs_datasets_equally_and_takes_the_cheapest_match():
    # GPT-5 scores 1/3 on dataset a (three questions) and 1 on b (one question): average 2/3.
    q = pd.DataFrame({"dataset": ["a", "a", "a", "b"]})
    scores = pd.DataFrame([[1, 1, 0], [1, 0, 0], [1, 0, 0], [0, 1, 0]], columns=POOL, dtype=float)
    costs = pd.DataFrame([[1, 10, 10]] * 4, columns=POOL, dtype=float)
    gain, save = paper_style(scores.to_numpy(), costs.to_numpy(), q, scores, costs)  # perfect predictions
    assert np.isclose(gain, 1 / (2 / 3) - 1)  # cheap on a, GPT-5 on b: 100%
    assert np.isclose(save, 1 - 13 / 40)
