"""Shared Redis connection for the cache, rate limits and budgets."""
import logging
import os

import redis.asyncio as redis

log = logging.getLogger("gateway")
client: redis.Redis | None = None


async def connect() -> None:
    """No REDIS_URL means cache and limits are off (unit tests). A set but unreachable URL fails startup."""
    global client
    url = os.getenv("REDIS_URL")
    if not url:
        log.warning("REDIS_URL not set: cache, rate limits and budgets disabled")
        return
    client = redis.from_url(url, decode_responses=True)
    await client.ping()


async def close() -> None:
    global client
    if client:
        await client.aclose()
        client = None
