"""Flatten LLMRouterBench result files into one table: one row per (question, model).

    python -m router_training.load_bench [--root data/llmrouterbench/bench-release] [--out data/bench.parquet]

Each JSON file holds one model's run on one dataset split. Dataset, split and model are read from the
file's own fields, not its path (the archive's folder layout isn't consistent).
"""
import argparse
import json
import re
from pathlib import Path

import pandas as pd

STAMP = re.compile(r"(\d{8}_\d{6})\.json$")  # files end in -YYYYMMDD_HHMMSS.json

# The paper's performance-cost setting: 13 flagship API models on 10 datasets, 12,446 questions.
FLAGSHIP_MODELS = [
    "claude-sonnet-4", "deepseek-r1-0528", "deepseek-v3-0324", "deepseek-v3.1-terminus", "gemini-2.5-flash",
    "gemini-2.5-pro", "glm-4.6", "gpt-5", "gpt-5-chat", "intern-s1", "kimi-k2-0905",
    "qwen3-235b-a22b-2507", "qwen3-235b-a22b-thinking-2507",
]
MAIN_SPLITS = {  # dataset -> split; the full splits, matching the paper's question counts
    "aime": "hybrid", "livemathbench": "test", "livecodebench": "test", "swe-bench": "verified", "gpqa": "test",
    "hle": "test", "mmlupro": "test_3000", "simpleqa": "test", "arenahard": "test", "tau2": "test",
}


def flagship(df: pd.DataFrame) -> pd.DataFrame:
    """Rows of the main setting only."""
    in_split = df["split"] == df["dataset"].map(MAIN_SPLITS)
    return df[in_split & df["model"].isin(FLAGSHIP_MODELS)].reset_index(drop=True)


def summary_markdown(main: pd.DataFrame) -> str:
    """Accuracy (%) per model and dataset, plus total cost, for the README."""
    acc = main.pivot_table(index="model", columns="dataset", values="score", aggfunc="mean") * 100
    acc = acc[list(MAIN_SPLITS)]
    acc["avg"] = acc.mean(axis=1)  # mean over datasets present (gpt-5-chat has no tau2)
    acc["total cost $"] = main.groupby("model")["cost"].sum()
    acc = acc.sort_values("avg", ascending=False).round(2)
    counts = main.groupby("dataset")["index"].nunique()[list(MAIN_SPLITS)]
    lines = [
        f"Questions per dataset: {', '.join(f'{d} {n}' for d, n in counts.items())} (total {counts.sum():,}).",
        "",
        "| model | " + " | ".join(acc.columns) + " |",
        "|" + "---|" * (len(acc.columns) + 1),
    ]
    lines += ["| " + m + " | " + " | ".join("–" if pd.isna(v) else f"{v:g}" for v in row) + " |"
              for m, row in acc.iterrows()]
    return "\n".join(lines) + "\n"


def read_file(path: Path) -> tuple[dict, list[dict]]:
    with path.open(encoding="utf-8") as f:
        d = json.load(f)
    meta = {"dataset": d["dataset_name"], "split": d["split"], "model": d["model_name"],
            "file": path.name, "time_taken_s": d.get("time_taken")}
    rows = [
        {
            "dataset": meta["dataset"], "split": meta["split"], "model": meta["model"],
            "index": r["index"], "score": r["score"], "cost": r["cost"],
            "prompt_tokens": r["prompt_tokens"], "completion_tokens": r["completion_tokens"],
            "query": r["origin_query"],
        }
        for r in d["records"]
    ]
    return meta, rows


def load(root: Path) -> pd.DataFrame:
    runs: dict[tuple, tuple[str, list[dict]]] = {}  # (dataset, split, model) -> (stamp, rows)
    dropped = 0
    for path in sorted(root.rglob("*.json")):
        meta, rows = read_file(path)
        key = (meta["dataset"], meta["split"], meta["model"])
        m = STAMP.search(path.name)
        stamp = m.group(1) if m else ""
        if key in runs:
            dropped += 1
            if stamp <= runs[key][0]:
                continue  # keep the newest run of a (dataset, split, model)
        runs[key] = (stamp, rows)
    df = pd.DataFrame([row for _, rows in runs.values() for row in rows])
    print(f"{len(runs)} runs kept, {dropped} older duplicate runs dropped, {len(df):,} rows")
    unscored = df["score"].isna()
    if unscored.any():  # e.g. simpleqa/test by intern-s1-new was never graded
        print("dropping unscored rows:", df[unscored].groupby(["dataset", "split", "model"]).size().to_dict())
    return df[~unscored].reset_index(drop=True)


def check(df: pd.DataFrame) -> None:
    """Fail loudly on data that would silently corrupt routing results."""
    key = ["dataset", "split", "model", "index"]
    dupes = df.duplicated(key).sum()
    assert dupes == 0, f"{dupes} duplicate (dataset, split, model, index) rows"
    assert df["score"].notna().all(), "missing scores"
    bad = df[(df["score"] < 0) | (df["score"] > 1)]
    assert bad.empty, f"scores outside [0, 1] in {bad['dataset'].unique()}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("data/llmrouterbench/bench-release"))
    ap.add_argument("--out", type=Path, default=Path("data/bench.parquet"))
    args = ap.parse_args()
    df = load(args.root)
    check(df)
    df.to_parquet(args.out, index=False)
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")

    main_df = flagship(df)
    expected = len(MAIN_SPLITS) * len(FLAGSHIP_MODELS) - 1  # gpt-5-chat has no tau2 run (no tool calling)
    runs = main_df.groupby(["dataset", "model"]).ngroups
    assert runs == expected, f"main setting has {runs} (dataset, model) runs, expected {expected}"
    report = Path("results/bench_flagship.md")
    report.parent.mkdir(exist_ok=True)
    report.write_text("# LLMRouterBench, performance-cost setting\n\n" + summary_markdown(main_df), encoding="utf-8")
    print(f"wrote {report}")


if __name__ == "__main__":
    main()
