"""How often would a semantic cache help, and how often would it serve the wrong answer?

    python -m evals.semantic_cache       # writes results/semantic_cache.md

- Paraphrases and near misses: evals/semantic_cache.tsv, 60 hand-written triples.
- Benchmark questions (needs data/): short training and validation questions, each looked up among all the others.
"""
import csv
from pathlib import Path

import numpy as np

from gateway.cache import numbers
from gateway.routing.embed import embed, fits
from router_training.embed_queries import path_for
from router_training.splits import load_table

THRESHOLDS = (0.85, 0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98)


def main() -> None:
    with Path(__file__).with_suffix(".tsv").open(encoding="utf-8") as f:
        triples = list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
    vecs = {c: embed([t[c] for t in triples]) for c in triples[0]}

    def hits(column: str, threshold: float) -> float:
        close = (vecs["question"] * vecs[column]).sum(axis=1) >= threshold
        same = [numbers(t["question"]) == numbers(t[column]) for t in triples]
        return (close & same).mean()

    q = load_table()[0]
    keep = ((q["split"] != "test") & q["query"].map(fits)).to_numpy()
    texts, emb = q["query"][keep].tolist(), np.load(path_for(64))[keep]
    norm = np.array([" ".join(t.lower().split()) for t in texts])
    nums = np.array([" ".join(numbers(t)) for t in texts])
    sim = emb @ emb.T
    sim[(norm[:, None] == norm) | (nums[:, None] != nums)] = -1
    nearest = sim.max(axis=1)

    lines = ["# Semantic cache: useful hits and wrong hits", "",
             f"{len(triples)} hand-written triples (question, paraphrase, near miss) and {len(texts):,} different "
             "benchmark questions, each looked up in a cache holding all the others. Prompts over 64 tokens are never "
             "looked up, and numbers must match.", "",
             "| similarity needed | paraphrases answered % | near misses answered wrongly % "
             "| benchmark questions matched to a different one % |", "|---|---|---|---|"]
    lines += [f"| {t:.2f} | {hits('paraphrase', t) * 100:.0f} | {hits('near_miss', t) * 100:.0f} "
              f"| {(nearest >= t).mean() * 100:.1f} |" for t in THRESHOLDS]
    lines += ["", "The last column slightly overstates errors: a few benchmark questions are rewordings of each other."]
    Path("results/semantic_cache.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
