import numpy as np
import pytest

from router_training.evaluate import mix_accuracy

COSTS, ACCS = np.array([1.0, 3.0, 5.0]), np.array([0.5, 0.7, 0.6])


@pytest.mark.parametrize(("cost", "expected"), [
    (1.0, 0.5),  # only the cheap model is affordable
    (2.0, 0.6),  # half cheap, half mid
    (5.0, 0.7),  # spending more on a worse model never helps: stay on mid
    (0.999999, 0.5),  # rounding below the cheapest model
])
def test_mix_accuracy(cost, expected):
    assert mix_accuracy(cost, COSTS, ACCS) == pytest.approx(expected)
