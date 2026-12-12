"""model="auto": the real router and embedding model, with mock LLM answers."""
import pytest
from fastapi.testclient import TestClient

from gateway.app import ChatRequest, _conversation_id, app
from gateway.routing.router import lambda_for
from tests.conftest import AUTH

client = TestClient(app, headers=AUTH)
EASY = "What is the capital of France?"


def ask(messages, quality=None):
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    headers = {} if quality is None else {"X-Quality": str(quality)}
    return client.post("/v1/chat/completions", json={"model": "auto", "messages": messages}, headers=headers)


def answered_by(r):
    assert r.status_code == 200, r.text
    return r.json()["choices"][0]["message"]["content"].removeprefix("mock answer from ")


def test_quality_header_moves_between_cheap_and_strong():
    hard = "Prove that every finite group of odd order is solvable."
    assert answered_by(ask(hard, 0)) == "cheap"
    assert answered_by(ask(hard, 1)) == "strong"
    assert ask(hard, 1.5).status_code == ask(hard, "high").status_code == 422


def test_lambda_for():
    assert lambda_for(0.5, 2.8) == 2.8 and lambda_for(1, 2.8) == 0
    assert lambda_for(0, 2.8) > lambda_for(0.1, 2.8) > 2.8


def test_conversation_is_always_routed_on_its_first_user_message(monkeypatch):
    seen = []
    monkeypatch.setattr("gateway.app.route", lambda text, quality: seen.append(text) or {"model": "cheap"})
    turns = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": [{"type": "text", "text": EASY}]}]
    later = [*turns, {"role": "assistant", "content": "Paris"}, {"role": "user", "content": "Prove Fermat's theorem"}]
    ask(turns), ask(later)
    assert seen == [EASY, EASY]
    first, second, other = (ChatRequest(model="auto", messages=m) for m in (turns, later, turns[1:]))
    assert _conversation_id("k", first) == _conversation_id("k", second) != _conversation_id("k", other)
    assert _conversation_id("k", first) != _conversation_id("k2", first)


@pytest.mark.parametrize("messages", [[{"role": "system", "content": "hi"}], [{"role": "user", "content": None}]])
def test_prompt_without_user_text_still_gets_an_answer(messages):
    assert answered_by(ask(messages)) in ("cheap", "strong")


def test_broken_router_falls_back_to_strong(monkeypatch):
    def boom(*a):
        raise RuntimeError("no router")

    monkeypatch.setattr("gateway.app.route", boom)
    assert answered_by(ask(EASY, 0)) == "strong"
