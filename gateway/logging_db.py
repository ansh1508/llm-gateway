"""Postgres request log: one row per call, failures included."""
import logging
import os

import asyncpg

log = logging.getLogger("gateway")

# Full schema from the guide up front; columns for later days (keys, router, cache, fallbacks) stay NULL until then.
SCHEMA = """
CREATE TABLE IF NOT EXISTS request_log (
    request_id          uuid PRIMARY KEY,
    created_at          timestamptz NOT NULL DEFAULT now(),
    api_key_id          text,
    conversation_id     text,
    requested_model     text NOT NULL,
    chosen_model        text,
    router_version      text,
    lambda              double precision,
    predicted_scores    jsonb,
    cache_status        text,
    prompt_tokens       integer,
    completion_tokens   integer,
    cost_usd            double precision,
    latency_total_ms    double precision NOT NULL,
    router_overhead_ms  double precision,
    provider_latency_ms double precision,
    status              integer NOT NULL,
    error_type          text,
    fallback_used       boolean,
    retries             integer
);
"""

COLUMNS = (
    "request_id", "api_key_id", "cache_status", "requested_model", "chosen_model", "prompt_tokens", "completion_tokens",
    "cost_usd", "latency_total_ms", "provider_latency_ms", "status", "error_type", "fallback_used", "retries",
    "conversation_id", "router_version", "lambda", "predicted_scores", "router_overhead_ms",
)
INSERT = (
    f"INSERT INTO request_log ({', '.join(COLUMNS)}) "
    f"VALUES ({', '.join(f'${i}' for i in range(1, len(COLUMNS) + 1))})"
)

pool: asyncpg.Pool | None = None


async def connect() -> None:
    """Open the pool and create the table. No DATABASE_URL means logging is off (unit tests)."""
    global pool
    url = os.getenv("DATABASE_URL")
    if not url:
        log.warning("DATABASE_URL not set: request logging disabled")
        return
    pool = await asyncpg.create_pool(url, min_size=1, max_size=5)
    async with pool.acquire() as conn:
        await conn.execute(SCHEMA)


async def close() -> None:
    global pool
    if pool:
        await pool.close()
        pool = None


async def write(row: dict) -> None:
    """Insert one row. A logging failure must never fail the user's request."""
    if pool is None:
        return
    try:
        await pool.execute(INSERT, *(row.get(c) for c in COLUMNS))
    except Exception:
        log.exception("failed to write request_log row %s", row.get("request_id"))
