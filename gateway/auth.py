"""API keys, per-key rate limit, per-key daily budget."""
import hmac
import os
import time
from datetime import UTC, datetime

from gateway import redis_store


def _parse_keys(raw: str) -> dict[str, str]:
    """GATEWAY_KEYS="name:secret,name2:secret2" -> {secret: name}."""
    keys = {}
    for pair in filter(None, (p.strip() for p in raw.split(","))):
        name, sep, secret = pair.partition(":")
        if not sep or not name or not secret:
            raise ValueError(f"bad GATEWAY_KEYS entry {name!r}: expected name:secret")
        keys[secret] = name
    return keys


KEYS = _parse_keys(os.getenv("GATEWAY_KEYS", ""))
RATE_LIMIT_PER_MIN = int(os.getenv("RATE_LIMIT_PER_MIN", "60"))
DAILY_BUDGET_USD = float(os.getenv("DAILY_BUDGET_USD", "1.0"))
# The key named "demo" is public: its rate limit is per visitor IP, and all visitors share one small budget.
DEMO = "demo"
DEMO_RATE_LIMIT_PER_MIN = int(os.getenv("DEMO_RATE_LIMIT_PER_MIN", "5"))
DEMO_DAILY_BUDGET_USD = float(os.getenv("DEMO_DAILY_BUDGET_USD", "0.05"))


def key_id_for(authorization: str | None) -> str | None:
    """The key's name for a valid "Bearer <secret>" header, else None."""
    if not authorization or not authorization.startswith("Bearer "):
        return None
    token = authorization.removeprefix("Bearer ").encode()
    for secret, name in KEYS.items():
        if hmac.compare_digest(secret.encode(), token):  # constant time: no timing leak of the secret
            return name
    return None


def _spend_key(key_id: str) -> str:
    return f"spend:{key_id}:{datetime.now(UTC).date()}"


async def check_limits(key_id: str, ip: str) -> str | None:
    """Error type if this request is over a limit, else None. Redis errors propagate: the caller fails closed."""
    r = redis_store.client
    if r is None:
        return None
    who, rate, budget = key_id, RATE_LIMIT_PER_MIN, DAILY_BUDGET_USD
    if key_id == DEMO:
        who, rate, budget = f"{key_id}:{ip}", DEMO_RATE_LIMIT_PER_MIN, DEMO_DAILY_BUDGET_USD
    window = f"rl:{who}:{int(time.time() // 60)}"  # fixed one-minute window
    async with r.pipeline(transaction=True) as p:
        p.incr(window)
        p.expire(window, 120)
        count, _ = await p.execute()
    if count > rate:
        return "rate_limited"
    # Checked before the call, so one request can overshoot by its own cost (bounded by MAX_TOKENS_CAP).
    if float(await r.get(_spend_key(key_id)) or 0) >= budget:
        return "budget_exceeded"
    return None


async def add_spend(key_id: str, cost_usd: float) -> None:
    r = redis_store.client
    if r is None or not cost_usd:
        return
    key = _spend_key(key_id)
    async with r.pipeline(transaction=True) as p:
        p.incrbyfloat(key, cost_usd)
        p.expire(key, 2 * 86400)
        await p.execute()
