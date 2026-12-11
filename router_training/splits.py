"""Freeze the train/val/test split (70/15/15 by question) and provide the leave-one-dataset-out folds.

    python -m router_training.splits        # writes router_training/splits.csv (committed; never tune on "test")

A question's split depends only on a hash of its text, so all models' rows and all copies of the same
question (tau2 repeats one opening line across up to 49 tasks) always land on the same side.
"""
import hashlib
from collections.abc import Iterator
from pathlib import Path

import pandas as pd

from router_training.load_bench import flagship

BENCH = Path("data/bench.parquet")
SPLITS = Path(__file__).with_name("splits.csv")
KEY = ["dataset", "index"]


def split_of(query: str) -> str:
    text = " ".join(query.lower().split())
    u = int.from_bytes(hashlib.sha256(f"v1:{text}".encode()).digest()[:8]) / 2**64
    return "train" if u < 0.70 else "val" if u < 0.85 else "test"


def questions(main: pd.DataFrame) -> pd.DataFrame:
    """One row per question. Two questions differ by an invisible line break between models: use the commonest text."""
    q = main.groupby(KEY)["query"].agg(lambda s: s.value_counts().index[0]).reset_index()
    return q.sort_values(KEY, ignore_index=True)


def load_splits() -> pd.DataFrame:
    return pd.read_csv(SPLITS)


def load_table() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(questions with their split, scores, costs): same row order in all three, one column per model."""
    main = flagship(pd.read_parquet(BENCH))
    q = questions(main).merge(load_splits(), on=KEY, how="left", validate="one_to_one")
    assert q["split"].notna().all(), "splits.csv doesn't cover this data: regenerate nothing, find out what changed"
    rows = pd.MultiIndex.from_frame(q[KEY])
    scores = main.pivot(index=KEY, columns="model", values="score").loc[rows].reset_index(drop=True)
    costs = main.pivot(index=KEY, columns="model", values="cost").loc[rows].reset_index(drop=True)
    return q, scores, costs


def leave_one_dataset_out(splits: pd.DataFrame) -> Iterator[tuple[str, pd.Series, pd.Series]]:
    """(held-out dataset, train mask, test mask): train on the other nine datasets, test on all of this one."""
    for name in sorted(splits["dataset"].unique()):
        held = splits["dataset"] == name
        yield name, ~held, held


def main() -> None:
    q = questions(flagship(pd.read_parquet(BENCH)))
    q["split"] = q["query"].map(split_of)
    q[[*KEY, "split"]].to_csv(SPLITS, index=False, lineterminator="\n")
    print(q["split"].value_counts(normalize=True).round(3).to_dict())
    print(pd.crosstab(q["dataset"], q["split"])[["train", "val", "test"]].to_string())


if __name__ == "__main__":
    main()
