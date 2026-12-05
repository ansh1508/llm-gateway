"""LiteLLM Router config: which real model sits behind each gateway model name."""
import os

from litellm import Router

# Both defaults are free: a local Ollama model and Gemini's free API tier.
MODELS = {
    "cheap": {
        "model": os.getenv("CHEAP_MODEL", "ollama_chat/qwen2.5:3b"),
        "api_base": os.getenv("OLLAMA_API_BASE", "http://localhost:11434"),
    },
    "strong": {"model": os.getenv("STRONG_MODEL", "gemini/gemini-2.5-flash")},
}


def build_router() -> Router:
    mock = os.getenv("GATEWAY_MOCK") == "1"  # tests and load tests: no network, no cost
    model_list = []
    for name, params in MODELS.items():
        p = {**params, "timeout": 60}
        if mock:
            p["mock_response"] = f"mock answer from {name}"
        model_list.append({"model_name": name, "litellm_params": p})
    return Router(model_list=model_list)
