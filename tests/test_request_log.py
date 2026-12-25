"""Needs the compose Postgres: docker compose up -d postgres. Skips if it isn't reachable."""
import asyncio
import json
import os
import uuid

import asyncpg
import pytest
from fastapi.testclient import TestClient

from tests.conftest import service_missing

DB_URL = os.environ.setdefault("DATABASE_URL", "postgresql://gateway:gateway@localhost:5432/gateway")

async def _ping():
    conn = await asyncpg.connect(DB_URL, timeout=3)
    await conn.close()


try:
    asyncio.run(_ping())
except Exception as e:
    service_missing(f"Postgres not reachable: {e}")

from gateway.app import app  # noqa: E402
from tests.conftest import AUTH  # noqa: E402


def msg():  # unique content: a cache hit would skip the provider and hide what we test
    return [{"role": "user", "content": str(uuid.uuid4())}]


def fetch_row(request_id: str):
    async def q():
        conn = await asyncpg.connect(DB_URL)
        try:
            return await conn.fetchrow("SELECT * FROM request_log WHERE request_id = $1", request_id)
        finally:
            await conn.close()

    return asyncio.run(q())


@pytest.fixture
def client():
    with TestClient(app, headers=AUTH) as c:  # "with" runs the lifespan, which opens the DB pool
        yield c


def test_success_is_logged(client):
    r = client.post("/v1/chat/completions", json={"model": "strong", "messages": msg()})
    assert r.status_code == 200
    row = fetch_row(r.headers["X-Request-ID"])
    assert row["status"] == 200 and row["error_type"] is None
    assert row["requested_model"] == "strong" and row["chosen_model"].startswith("gemini/")
    assert row["prompt_tokens"] > 0 and row["completion_tokens"] > 0
    assert row["cost_usd"] > 0  # list price for Gemini, though the free tier charges nothing
    assert row["latency_total_ms"] >= row["provider_latency_ms"] > 0
    assert row["fallback_used"] is False


def test_fallback_is_logged(client, monkeypatch):
    from gateway.providers import build_router

    monkeypatch.setenv("GATEWAY_MOCK_FAIL", "strong")
    monkeypatch.setattr("gateway.app.router", build_router())
    r = client.post("/v1/chat/completions", json={"model": "strong", "messages": msg()})
    assert r.status_code == 200
    row = fetch_row(r.headers["X-Request-ID"])
    assert row["requested_model"] == "strong" and row["fallback_used"] is True
    assert row["chosen_model"].startswith("ollama_chat/")  # the model that actually answered


def test_rejected_request_is_logged(client):
    r = client.post("/v1/chat/completions", json={"model": "gpt-9", "messages": msg()})
    assert r.status_code == 400
    row = fetch_row(r.headers["X-Request-ID"])
    assert row["status"] == 400 and row["error_type"] == "unknown_model"


def test_provider_failure_is_logged(client, monkeypatch):
    async def boom(**kw):
        raise RuntimeError("provider down")

    monkeypatch.setattr("gateway.app.router.acompletion", boom)
    r = client.post("/v1/chat/completions", json={"model": "cheap", "messages": msg()})
    assert r.status_code == 502
    row = fetch_row(r.headers["X-Request-ID"])
    assert row["status"] == 502 and row["error_type"] == "RuntimeError"
    assert row["chosen_model"].startswith("ollama_chat/") and row["cost_usd"] is None


def test_auto_decision_is_logged(client):
    body = {"model": "auto", "messages": msg()}
    r = client.post("/v1/chat/completions", json=body, headers={"X-Quality": "1"})
    assert r.status_code == 200
    row = fetch_row(r.headers["X-Request-ID"])
    assert row["requested_model"] == "auto" and row["chosen_model"] == r.headers["X-Chosen-Model"]
    assert row["router_version"] and row["lambda"] == 0 and row["router_overhead_ms"] > 0
    scores = json.loads(row["predicted_scores"])
    assert len(scores) == 2 and all(0 <= s <= 1 for s in scores.values())
    assert row["conversation_id"]
