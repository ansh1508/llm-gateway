import hashlib

import pandas as pd

from router_training.leave_one_out import without_copies
from router_training.pool import oracle
from router_training.splits import leave_one_dataset_out, load_splits, split_of


def test_test_split_is_frozen():
    """If this fails, the test set changed and published numbers are void. Restore splits.csv, not the hash."""
    test = load_splits().query("split == 'test'")
    ids = "\n".join(f"{d}/{i}" for d, i in zip(test["dataset"], test["index"], strict=True))
    digest = hashlib.sha256(ids.encode()).hexdigest()
    assert digest == "08ca9926b9e984ca965070de8da0e081a3732a268231f3554e50dc400f26e422"


def test_copies_of_a_question_share_a_split():
    for i in range(200):
        assert split_of(f"Question {i}?") == split_of(f"  question\n{i}? ")


def test_leave_one_dataset_out_never_trains_on_the_held_out_dataset():
    splits = load_splits()
    folds = list(leave_one_dataset_out(splits))
    assert len(folds) == 10
    for name, train, test in folds:
        assert name not in set(splits[train]["dataset"]) and set(splits[test]["dataset"]) == {name}
        assert (train ^ test).all()


def test_copies_of_held_out_questions_leave_the_training_set():
    queries = pd.Series(["Same question?", " same  QUESTION? ", "Another one"])
    held = pd.Series([True, False, False])
    assert without_copies(queries, ~held, held).tolist() == [False, False, True]


def test_oracle_takes_cheapest_model_with_the_best_score():
    scores = pd.DataFrame({"cheap": [1.0, 0.0, 0.0], "strong": [1.0, 1.0, 0.0]})
    costs = pd.DataFrame({"cheap": [1.0, 1.0, 1.0], "strong": [9.0, 9.0, 9.0]})
    best, cost = oracle(scores, costs)
    assert best.tolist() == [1.0, 1.0, 0.0]
    assert cost.tolist() == [1.0, 9.0, 1.0]  # nobody right: the cheapest wrong answer
