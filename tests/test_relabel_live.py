import httpx
import pytest

from router_training import relabel_live
from router_training.relabel_live import ask, score


@pytest.mark.parametrize(("dataset", "answer", "truth", "expected"), [
    ("mmlupro", "It could be answer: A, but no.\nAnswer: C", "C", 1),  # the last one counts
    ("mmlupro", "The final answer is $\\boxed{\\text{C}}$", "C", 1),
    ("gpqa", "Answer: $B", "B", 1),
    ("gpqa", "I ran out of", "B", 0),
    ("aime", "So \\boxed{033}", "33", 1),
    ("livemathbench", "\\boxed{\\frac{1}{2}}", "$0.5$", 1),
    ("livemathbench", "\\boxed{x^{2}+1}", "$x^{2} + 1$", 1),
    ("livemathbench", "the answer is 4049", "$4049$", 0),  # the prompt demands a box
    ("livemathbench", "\\boxed{}", "", 0),
])
def test_score(dataset, answer, truth, expected):
    assert score(dataset, answer, truth) == expected


def test_a_stand_in_models_answer_is_never_used_as_a_label(monkeypatch):
    monkeypatch.setattr(relabel_live.time, "sleep", lambda s: None)

    def gateway(request):
        return httpx.Response(200, json={"ok": True}, headers={"X-Chosen-Model": "cheap-model"})

    with httpx.Client(base_url="http://gateway", transport=httpx.MockTransport(gateway)) as client:
        assert ask(client, "cheap", "cheap-model", "q") == {"ok": True}
        assert ask(client, "strong", "strong-model", "q") is None  # the gateway fell back


def test_provider_timeout_can_be_raised(monkeypatch):
    from gateway.providers import build_router
    monkeypatch.setenv("PROVIDER_TIMEOUT_S", "240")
    assert {m["litellm_params"]["timeout"] for m in build_router().model_list} == {240}
