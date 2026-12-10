"""OpenAI-compatible gateway: POST /v1/chat/completions."""
import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Literal

import litellm
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field

load_dotenv()  # before importing providers, which reads env vars

from gateway import logging_db  # noqa: E402
from gateway.providers import MODELS, build_router  # noqa: E402

MAX_TOKENS_CAP = 1024  # reasoning models can write very long answers; keeps free-tier quota safe

log = logging.getLogger("gateway")
router = build_router()


@asynccontextmanager
async def lifespan(app: FastAPI):
    await logging_db.connect()
    yield
    await logging_db.close()


app = FastAPI(title="llm-gateway", lifespan=lifespan)


class Message(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str | list | None = None


class ChatRequest(BaseModel):
    model: str
    messages: list[Message] = Field(min_length=1)
    max_tokens: int | None = Field(default=None, gt=0)
    temperature: float | None = Field(default=None, ge=0, le=2)
    stream: bool = False


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatRequest, response: Response):
    request_id = uuid.uuid4()
    t0 = time.perf_counter()
    row = {"request_id": request_id, "requested_model": req.model, "status": 500}  # 500 until proven otherwise
    try:
        resp = await _complete(req, row)
        row["status"] = 200
    except HTTPException as e:
        row["status"] = e.status_code
        e.headers = {"X-Request-ID": str(request_id)}
        raise
    finally:
        row["latency_total_ms"] = (time.perf_counter() - t0) * 1000
        await logging_db.write(row)
    response.headers["X-Request-ID"] = str(request_id)
    return resp.model_dump()


async def _complete(req: ChatRequest, row: dict):
    """Validate, call the provider, and fill the log row as facts become known."""
    if req.model not in MODELS:
        row["error_type"] = "unknown_model"
        raise HTTPException(400, f"unknown model {req.model!r}; use one of {sorted(MODELS)}")
    if req.stream:
        row["error_type"] = "stream_unsupported"
        raise HTTPException(400, "streaming is not supported yet")

    row["chosen_model"] = MODELS[req.model]["model"]
    t = time.perf_counter()
    try:
        resp = await router.acompletion(
            model=req.model,
            messages=[m.model_dump(exclude_none=True) for m in req.messages],
            max_tokens=min(req.max_tokens or MAX_TOKENS_CAP, MAX_TOKENS_CAP),
            temperature=req.temperature,
        )
    except Exception as e:
        # Full details go to the server log only: provider errors contain tracebacks and internal paths.
        row["error_type"] = type(e).__name__
        log.exception("provider error for %s", req.model)
        if isinstance(e, litellm.Timeout):
            raise HTTPException(504, "provider timeout") from e
        if isinstance(e, litellm.RateLimitError):
            raise HTTPException(429, "provider rate limit") from e
        raise HTTPException(502, f"provider error: {type(e).__name__}") from e
    finally:
        row["provider_latency_ms"] = (time.perf_counter() - t) * 1000

    hidden = resp._hidden_params
    attempts = hidden.get("additional_headers") or {}
    row["chosen_model"] = hidden.get("litellm_model_name", row["chosen_model"])  # differs after a fallback
    row["fallback_used"] = attempts.get("x-litellm-attempted-fallbacks", 0) > 0
    row["retries"] = attempts.get("x-litellm-attempted-retries")
    row["prompt_tokens"] = resp.usage.prompt_tokens
    row["completion_tokens"] = resp.usage.completion_tokens
    row["cost_usd"] = hidden.get("response_cost")  # list price of the model that answered, even on free tiers
    return resp
