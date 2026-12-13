"""LiteLLM Router config: which real model sits behind each gateway model name, and what happens when one fails."""
import os

from litellm import Router

# Both defaults are free: a local Ollama model and Gemini's free API tier.
MODELS = {
    "cheap": {
        "model": os.getenv("CHEAP_MODEL", "ollama_chat/qwen2.5:3b"),
        "api_base": os.getenv("OLLAMA_API_BASE", "http://localhost:11434"),
    },
    "strong": {"model": os.getenv("STRONG_MODEL", "gemini/gemini-3.5-flash-lite")},
}

RELIABILITY = {
    "num_retries": 2,  # same model again on retryable errors (timeouts, 5xx, 429); auth errors are not retried
    "fallbacks": [{"strong": ["cheap"]}, {"cheap": ["strong"]}],  # then the other model
    "context_window_fallbacks": [{"cheap": ["strong"]}],  # prompt too long for the small local model
    "allowed_fails": 2,  # failures in a minute before a model is skipped...
    "cooldown_time": 60,  # ...for this many seconds (saves a doomed call when a key is broken)
}


def build_router() -> Router:
    # GATEWAY_MOCK=1: fake answers, no network, no cost. GATEWAY_MOCK_FAIL=strong makes that mock fail (fallback demo).
    mock = os.getenv("GATEWAY_MOCK") == "1"
    failing = set(filter(None, os.getenv("GATEWAY_MOCK_FAIL", "").split(",")))
    model_list = []
    for name, params in MODELS.items():
        p = {**params, "timeout": float(os.getenv("PROVIDER_TIMEOUT_S", "60")),
             "drop_params": True}  # newer Gemini models reject temperature: ignore it, don't fail over
        if mock:
            p["mock_response"] = Exception(f"mock failure in {name}") if name in failing else f"mock answer from {name}"
        model_list.append({"model_name": name, "litellm_params": p})
    return Router(model_list=model_list, **RELIABILITY)
