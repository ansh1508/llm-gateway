from fastapi.testclient import TestClient

from gateway.app import app
from tests.conftest import AUTH

client = TestClient(app, headers=AUTH)
MSG = [{"role": "user", "content": "hi"}]


def test_missing_or_wrong_key_is_401():
    anon = TestClient(app)
    assert anon.post("/v1/chat/completions", json={"model": "cheap", "messages": MSG}).status_code == 401
    bad = anon.post(
        "/v1/chat/completions", json={"model": "cheap", "messages": MSG}, headers={"Authorization": "Bearer nope"}
    )
    assert bad.status_code == 401


def test_parse_keys():
    from gateway.auth import _parse_keys

    assert _parse_keys("a:s1, b:s2,") == {"s1": "a", "s2": "b"}
    try:
        _parse_keys("no-secret")
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def test_both_models_answer():
    for name in ("cheap", "strong"):
        r = client.post("/v1/chat/completions", json={"model": name, "messages": MSG})
        assert r.status_code == 200, r.text
        assert r.json()["choices"][0]["message"]["content"] == f"mock answer from {name}"


def test_broken_provider_falls_back(monkeypatch):
    from gateway.providers import build_router

    monkeypatch.setenv("GATEWAY_MOCK_FAIL", "strong")
    monkeypatch.setattr("gateway.app.router", build_router())
    r = client.post("/v1/chat/completions", json={"model": "strong", "messages": MSG})
    assert r.status_code == 200, r.text
    assert r.json()["choices"][0]["message"]["content"] == "mock answer from cheap"


def test_setting_a_model_rejects_is_ignored():
    """Newer Gemini models refuse temperature; that used to send the request to the cheap model."""
    r = client.post("/v1/chat/completions", json={"model": "strong", "messages": MSG, "temperature": 0})
    assert r.json()["choices"][0]["message"]["content"] == "mock answer from strong"


def test_both_providers_broken_is_502(monkeypatch):
    from gateway.providers import build_router

    monkeypatch.setenv("GATEWAY_MOCK_FAIL", "strong,cheap")
    monkeypatch.setattr("gateway.app.router", build_router())
    r = client.post("/v1/chat/completions", json={"model": "strong", "messages": MSG})
    assert r.status_code == 502


def test_unknown_model_rejected():
    r = client.post("/v1/chat/completions", json={"model": "gpt-9", "messages": MSG})
    assert r.status_code == 400


def test_stream_rejected():
    r = client.post("/v1/chat/completions", json={"model": "cheap", "messages": MSG, "stream": True})
    assert r.status_code == 400


def test_provider_error_is_502_without_internals(monkeypatch):
    async def boom(**kw):
        raise RuntimeError(r"secret path C:\internal\file.py")

    monkeypatch.setattr("gateway.app.router.acompletion", boom)
    r = client.post("/v1/chat/completions", json={"model": "cheap", "messages": MSG})
    assert r.status_code == 502
    assert "internal" not in r.text


def test_bad_input_rejected():
    assert client.post("/v1/chat/completions", json={"model": "cheap", "messages": []}).status_code == 422
    bad_role = [{"role": "hacker", "content": "x"}]
    assert client.post("/v1/chat/completions", json={"model": "cheap", "messages": bad_role}).status_code == 422


def _metric(name: str, **labels) -> float:
    from prometheus_client import REGISTRY

    return REGISTRY.get_sample_value(name, labels) or 0.0


def test_metrics_follow_requests(monkeypatch):
    from gateway.providers import MODELS, build_router

    cheap, strong = MODELS["cheap"]["model"], MODELS["strong"]["model"]
    ok = _metric("llm_requests_total", model=strong, status="200")
    client.post("/v1/chat/completions", json={"model": "strong", "messages": MSG})
    assert _metric("llm_requests_total", model=strong, status="200") == ok + 1
    assert _metric("llm_cost_usd_total", model=strong) > 0

    fb = _metric("llm_fallbacks_total", from_model="strong", to_model=cheap)
    with monkeypatch.context() as m:
        m.setenv("GATEWAY_MOCK_FAIL", "strong")
        m.setattr("gateway.app.router", build_router())
        client.post("/v1/chat/completions", json={"model": "strong", "messages": MSG})
    assert _metric("llm_fallbacks_total", from_model="strong", to_model=cheap) == fb + 1

    errs = _metric("llm_provider_errors_total", provider="ollama_chat", error_type="RuntimeError")

    async def boom(**kw):
        raise RuntimeError("down")

    monkeypatch.setattr("gateway.app.router.acompletion", boom)
    client.post("/v1/chat/completions", json={"model": "cheap", "messages": MSG})
    assert _metric("llm_provider_errors_total", provider="ollama_chat", error_type="RuntimeError") == errs + 1

    # Junk model names from clients must not become label values.
    client.post("/v1/chat/completions", json={"model": "junk-123", "messages": MSG})
    body = client.get("/metrics").text
    assert "llm_requests_total" in body and "junk-123" not in body
