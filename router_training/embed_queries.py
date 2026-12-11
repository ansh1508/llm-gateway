"""Embed every question once and save to data/embeddings_<tokens>.npy, rows in splits.csv order.

    python -m router_training.embed_queries [--max-tokens N]
"""
import argparse
import time

import numpy as np

from gateway.routing.embed import MAX_TOKENS, embed
from router_training.splits import load_table


def path_for(max_tokens: int) -> str:
    return f"data/embeddings_{max_tokens}.npy"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    n = ap.parse_args().max_tokens
    texts = load_table()[0]["query"]
    order = texts.str.len().sort_values().index  # similar lengths together: less padding, much faster
    out, t0 = None, time.time()
    for i in range(0, len(order), 32):
        idx = order[i:i + 32]
        vecs = embed(texts[idx].tolist(), n)
        if out is None:
            out = np.zeros((len(texts), vecs.shape[1]), dtype=np.float32)
        out[idx] = vecs
    # The gateway embeds one prompt at a time: that must give the same vector as this batched run.
    for i in (0, len(texts) // 2, len(texts) - 1):
        assert out[i] @ embed([texts[i]], n)[0] > 0.999, "batched and single embeddings differ"
    np.save(path_for(n), out)
    print(f"{out.shape} -> {path_for(n)} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
