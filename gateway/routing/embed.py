"""Query embeddings with bge-small-en-v1.5 on CPU. Used by both router training and the live gateway."""
from functools import lru_cache

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

MODEL = "BAAI/bge-small-en-v1.5"
REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"  # pinned: the router needs its training embeddings
# Longer prompts are represented by their start. On validation data 64 routed as well as 128, 256 or 512, and it is the
# only length under 30 ms p95 on CPU (see README). Changing it means re-embedding and retraining.
MAX_TOKENS = 64


@lru_cache
def _load(max_tokens: int) -> tuple[Tokenizer, ort.InferenceSession]:
    tok = Tokenizer.from_file(hf_hub_download(MODEL, "tokenizer.json", revision=REVISION))
    tok.enable_truncation(max_tokens)
    tok.enable_padding(pad_id=0, pad_token="[PAD]")
    path = hf_hub_download(MODEL, "onnx/model.onnx", revision=REVISION)
    return tok, ort.InferenceSession(path, providers=["CPUExecutionProvider"])


def embed(texts: list[str], max_tokens: int = MAX_TOKENS) -> np.ndarray:
    """(n, 384) float32, unit length, so a dot product is cosine similarity."""
    tok, session = _load(max_tokens)
    enc = tok.encode_batch(texts)
    out = session.run(None, {
        "input_ids": np.array([e.ids for e in enc], dtype=np.int64),
        "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64),
        "token_type_ids": np.array([e.type_ids for e in enc], dtype=np.int64),
    })[0][:, 0]  # bge uses the first ([CLS]) token as the sentence vector
    return (out / np.linalg.norm(out, axis=1, keepdims=True)).astype(np.float32)


def fits(text: str) -> bool:
    """True if the whole text is embedded, not just its first MAX_TOKENS tokens."""
    return not _load(MAX_TOKENS)[0].encode(text).overflowing
