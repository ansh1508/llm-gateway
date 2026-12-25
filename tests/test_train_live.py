import json

import numpy as np
import pytest

from router_training.train_live import labels, settings


def test_labels_keep_only_questions_both_models_answered(tmp_path):
    path = tmp_path / "labels.jsonl"
    rows = [("gpqa", 1, "cheap", "a"), ("gpqa", 1, "strong", "b"), ("gpqa", 2, "cheap", "a")]

    def write():
        made = [{"dataset": d, "index": i, "tier": t, "model": m, "score": 1.0, "cost": 0.0} for d, i, t, m in rows]
        path.write_text("\n".join(map(json.dumps, made)))

    write()
    assert labels(path).index.to_list() == [("gpqa", 1)]
    rows.append(("gpqa", 2, "strong", "a newer model"))
    write()
    with pytest.raises(AssertionError, match="mix models"):
        labels(path)


@pytest.mark.parametrize("cheap_is_good_at", [0, None])
def test_default_setting_saves_money_only_where_it_is_safe(cheap_is_good_at):
    """Two kinds of question; cheap handles one of them, or neither. The default is never 0."""
    kind = np.arange(200) % 2
    emb, fold = np.eye(2)[kind], np.arange(200) // 2 % 5
    scores = np.column_stack([kind == cheap_is_good_at, np.ones(200)]).astype(float)
    costs = np.tile([0.0, 0.002], (200, 1))
    found = settings(10, emb, scores, costs, fold)
    gap = scores[kind == 1, 1].mean() - scores[kind == 1, 0].mean()
    assert 0 < found["matches Best Single"] * 0.002 < gap  # kind 1 still goes to strong
