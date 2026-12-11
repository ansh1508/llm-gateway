import json

import pandas as pd
import pytest

from router_training.load_bench import check, load


def write_run(root, name, model, scores, dataset="gpqa", split="test"):
    records = [
        {"index": i, "origin_query": f"q{i}", "prompt": "", "prediction": "", "ground_truth": "", "raw_output": "",
         "score": s, "cost": 0.01, "prompt_tokens": 10, "completion_tokens": 5}
        for i, s in enumerate(scores)
    ]
    d = {"dataset_name": dataset, "split": split, "model_name": model, "time_taken": 1.0, "records": records}
    (root / name).write_text(json.dumps(d), encoding="utf-8")


def test_keeps_newest_run_and_drops_unscored(tmp_path):
    write_run(tmp_path, "gpqa-test-m-20250101_000000.json", "m", [0.0, 0.0])
    write_run(tmp_path, "gpqa-test-m-20251231_235959.json", "m", [1.0, None])  # newer, one ungraded
    write_run(tmp_path, "gpqa-test-other-20250601_000000.json", "other", [1.0, 0.0])
    df = load(tmp_path)
    m = df[df.model == "m"]
    assert m["score"].tolist() == [1.0]  # newest run won, its unscored row was dropped
    assert len(df[df.model == "other"]) == 2
    check(df)


def test_check_rejects_bad_scores():
    row = {"dataset": "d", "split": "s", "model": "m", "index": 0, "score": 1.5}
    with pytest.raises(AssertionError, match="outside"):
        check(pd.DataFrame([row]))
    with pytest.raises(AssertionError, match="duplicate"):
        check(pd.DataFrame([{**row, "score": 1.0}] * 2))
