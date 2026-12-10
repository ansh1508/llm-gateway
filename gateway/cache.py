"""Exact-match response cache in Redis. Semantic cache comes in week 3."""
import hashlib
import json
import logging
import os

from gateway import redis_store

log = logging.getLogger("gateway")
TTL_S = int(os.getenv("CACHE_TTL_S", "3600"))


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
