"""Cache, rate limit and budget. Needs the compose Redis: docker compose up -d redis. Skips if it isn't reachable."""
import asyncio
import os
import uuid

import pytest
import redis.asyncio as redis
from fastapi.testclient import TestClient

from tests.conftest import service_missing

# Always a dedicated database: these tests flush it, so never inherit REDIS_URL (it could be real data).
REDIS_URL = os.environ["REDIS_URL"] = os.getenv("TEST_REDIS_URL", "redis://localhost:6379/15")


async def _flush():
    r = redis.from_url(REDIS_URL)
    try:
        await r.flushdb()
    finally:
        await r.aclose()


try:
    asyncio.run(_flush())
except Exception as e:
    service_missing(f"Redis not reachable: {e}")

from gateway import auth, cache  # noqa: E402
from gateway.app import app  # noqa: E402
from tests.conftest import AUTH  # noqa: E402


@pytest.fixture
def client():
    asyncio.run(_flush())
    with TestClient(app, headers=AUTH) as c:
        yield c


def ask(client, content=None, model="strong", headers=None):
    msg = [{"role": "user", "content": content or str(uuid.uuid4())}]  # unique by default: no accidental cache hit
    return client.post("/v1/chat/completions", json={"model": model, "messages": msg}, headers=headers)


def test_repeat_request_served_from_cache(client, monkeypatch):
    first = ask(client, "same question")
    assert first.status_code == 200 and first.headers["X-Cache"] == "miss"

    async def must_not_call(**kw):
        raise AssertionError("provider called on a cache hit")

    monkeypatch.setattr("gateway.app.router.acompletion", must_not_call)
    second = ask(client, "same question")
    assert second.status_code == 200 and second.headers["X-Cache"] == "exact"
    assert second.json() == first.json()
    monkeypatch.undo()
    assert ask(client, "same question", model="cheap").headers["X-Cache"] == "miss"  # other model, other entry


def test_failures_are_not_cached(client, monkeypatch):
    async def boom(**kw):
        raise RuntimeError("down")

    with monkeypatch.context() as m:
        m.setattr("gateway.app.router.acompletion", boom)
        assert ask(client, "q").status_code == 502
    assert ask(client, "q").headers["X-Cache"] == "miss"


def test_fallback_answers_are_not_cached(client, monkeypatch):
    from gateway.providers import build_router

    with monkeypatch.context() as m:
        m.setenv("GATEWAY_MOCK_FAIL", "strong")
        m.setattr("gateway.app.router", build_router())
        assert "from cheap" in ask(client, "q").text
    assert "from strong" in ask(client, "q").text  # strong is back: no stale stand-in answer


def test_rate_limit_per_key(client, monkeypatch):
    monkeypatch.setattr(auth, "RATE_LIMIT_PER_MIN", 2)
    assert [ask(client).status_code for _ in range(3)] == [200, 200, 429]
    other = ask(client, headers={"Authorization": "Bearer other-key"})
    assert other.status_code == 200  # limits are per key


def test_daily_budget_per_key(client, monkeypatch):
    monkeypatch.setattr(auth, "DAILY_BUDGET_USD", 0.00001)  # one mock Gemini call costs ~$0.00005 at list price
    assert ask(client).status_code == 200
    r = ask(client)
    assert r.status_code == 429 and "budget" in r.text


def test_public_demo_key_is_limited_per_visitor_with_one_shared_budget(monkeypatch):
    monkeypatch.setitem(auth.KEYS, "public", "demo")
    monkeypatch.setattr(auth, "DEMO_RATE_LIMIT_PER_MIN", 2)
    asyncio.run(_flush())
    demo = {"Authorization": "Bearer public"}
    with TestClient(app, headers=demo, client=("1.1.1.1", 1)) as a:
        assert [ask(a).status_code for _ in range(3)] == [200, 200, 429]
    with TestClient(app, headers=demo, client=("2.2.2.2", 1)) as b:
        assert ask(b).status_code == 200
        monkeypatch.setattr(auth, "DEMO_DAILY_BUDGET_USD", 0.00001)  # already spent by the calls above
        r = ask(b)
        assert r.status_code == 429 and "budget" in r.text
        assert ask(b, headers=AUTH).status_code == 200  # private keys are unaffected


def test_cache_hit_does_not_spend_budget(client, monkeypatch):
    monkeypatch.setattr(auth, "DAILY_BUDGET_USD", 0.00008)  # room for one paid call only
    assert ask(client, "cached").status_code == 200
    for _ in range(3):
        assert ask(client, "cached").headers["X-Cache"] == "exact"
    assert ask(client).status_code == 200  # still under budget: hits cost nothing


def test_auto_cache_entries_are_separate_per_quality(client):
    def auto(quality):
        return ask(client, "same question", model="auto", headers={"X-Quality": quality}).headers["X-Cache"]

    assert [auto("0"), auto("1"), auto("1")] == ["miss", "miss", "exact"]


def test_semantic_cache(client, monkeypatch):
    q, paraphrase = "How do I install Docker on Ubuntu?", "How do I install Docker on Ubuntu"
    assert ask(client, q).headers["X-Cache"] == "miss"
    assert ask(client, paraphrase).headers["X-Cache"] == "miss"  # off by default

    monkeypatch.setattr(cache, "SEMANTIC_THRESHOLD", 0.95)
    asyncio.run(_flush())
    first = ask(client, q)
    second = ask(client, paraphrase)
    assert second.headers["X-Cache"] == "semantic" and second.json() == first.json()
    assert ask(client, "Why do cats purr?").headers["X-Cache"] == "miss"
    assert ask(client, paraphrase, model="cheap").headers["X-Cache"] == "miss"
    other = {"Authorization": "Bearer other-key"}
    assert ask(client, "How do I install Docker on Ubuntu ?", headers=other).headers["X-Cache"] == "miss"


def test_semantic_cache_skips_what_it_would_get_wrong(client, monkeypatch):
    monkeypatch.setattr(cache, "SEMANTIC_THRESHOLD", 0.95)
    ask(client, "Who won the 2018 FIFA World Cup?")
    assert ask(client, "Who won the 2022 FIFA World Cup?").headers["X-Cache"] == "miss"  # another number
    long = "Summarise this text. " + "The meeting covered many topics. " * 30
    ask(client, long + "It ended early.")
    assert ask(client, long + "It ended late.").headers["X-Cache"] == "miss"  # differs after the embedded part

    def chat(last):
        messages = [{"role": "user", "content": "Pick one"}, {"role": "assistant", "content": last},
                    {"role": "user", "content": "Why do cats purr?"}]
        return client.post("/v1/chat/completions", json={"model": "strong", "messages": messages}).headers["X-Cache"]

    assert [chat("A"), chat("B")] == ["miss", "miss"]  # conversations depend on their history
