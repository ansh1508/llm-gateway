"""Response cache in Redis: exact match, and an optional semantic match for single-shot prompts."""
import asyncio
import base64
import hashlib
import json
import logging
import os
import re

import numpy as np

from gateway import redis_store
from gateway.routing.embed import embed, fits

log = logging.getLogger("gateway")
TTL_S = int(os.getenv("CACHE_TTL_S", "3600"))
# Cosine similarity needed for a semantic hit. Unset = off, because wrong hits are real: see results/semantic_cache.md.
SEMANTIC_THRESHOLD = float(os.getenv("SEMANTIC_CACHE_THRESHOLD") or 0)
SEMANTIC_ENTRIES = 500  # shortcut: newest prompts per namespace, compared one by one; use a vector index beyond this


def key_for(request: dict) -> str:
    """Hash of the whole request: any change to model, messages or params is a different entry."""
    return "cache:" + hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()


async def get(key: str) -> dict | None:
    if redis_store.client is None:
        return None
    try:
        raw = await redis_store.client.get(key)
    except Exception:
        log.exception("cache read failed; treating as miss")
        return None
    return json.loads(raw) if raw else None


async def put(key: str, value: dict) -> None:
    if redis_store.client is None:
        return
    try:
        await redis_store.client.set(key, json.dumps(value), ex=TTL_S)
    except Exception:
        log.exception("cache write failed")


def numbers(text: str) -> list[str]:
    """Embeddings barely notice a changed number, so a semantic hit also needs the same ones."""
    return re.findall(r"\d+(?:\.\d+)?", text)


class Semantic:
    """One single-shot prompt's place in the semantic cache: the caller's own prompts with identical settings."""

    def __init__(self, namespace: str, text: str, vec: np.ndarray):
        self.namespace, self.numbers, self.vec = namespace, numbers(text), vec

    async def get(self) -> dict | None:
        """The answer to the most similar earlier prompt, if it is similar enough."""
        try:
            entries = [json.loads(e) for e in await redis_store.client.lrange(self.namespace, 0, -1)]
        except Exception:
            log.exception("semantic cache read failed; treating as miss")
            return None
        entries = [e for e in entries if e["numbers"] == self.numbers]
        if not entries:
            return None
        sims = np.array([np.frombuffer(base64.b64decode(e["vec"]), dtype=np.float32) for e in entries]) @ self.vec
        best = int(sims.argmax())
        return await get(entries[best]["key"]) if sims[best] >= SEMANTIC_THRESHOLD else None

    async def put(self, key: str) -> None:
        """Point this prompt at the answer already stored under its exact-cache key."""
        entry = {"vec": base64.b64encode(self.vec.tobytes()).decode(), "numbers": self.numbers, "key": key}
        try:
            async with redis_store.client.pipeline(transaction=True) as p:
                p.lpush(self.namespace, json.dumps(entry))
                p.ltrim(self.namespace, 0, SEMANTIC_ENTRIES - 1)
                p.expire(self.namespace, TTL_S)
                await p.execute()
        except Exception:
            log.exception("semantic cache write failed")


async def semantic(key_id: str, request: dict) -> Semantic | None:
    """None when the cache is off or the prompt doesn't suit it: a conversation, non-text, or too long to embed."""
    users = [m for m in request["messages"] if m["role"] == "user"]
    others = [m for m in request["messages"] if m["role"] != "user"]
    if not SEMANTIC_THRESHOLD or redis_store.client is None or len(users) != 1:
        return None
    text = users[0]["content"]
    if not isinstance(text, str) or any(m["role"] != "system" for m in others):
        return None
    try:
        if not await asyncio.to_thread(fits, text):
            return None
        vec = (await asyncio.to_thread(embed, [text]))[0]
    except Exception:
        log.exception("embedding failed; skipping the semantic cache")
        return None
    # Per API key: a near match must never show one caller an answer to another caller's prompt.
    return Semantic("sem:" + key_for({**request, "messages": others, "key_id": key_id}), text, vec)
