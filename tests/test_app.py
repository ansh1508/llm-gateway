import os

os.environ["GATEWAY_MOCK"] = "1"  # must be set before the app builds its router

from fastapi.testclient import TestClient  # noqa: E402

from gateway.app import app  # noqa: E402

client = TestClient(app)
MSG = [{"role": "user", "content": "hi"}]


def test_both_models_answer():
    for name in ("cheap", "strong"):
        r = client.post("/v1/chat/completions", json={"model": name, "messages": MSG})
        assert r.status_code == 200, r.text
        assert r.json()["choices"][0]["message"]["content"] == f"mock answer from {name}"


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
