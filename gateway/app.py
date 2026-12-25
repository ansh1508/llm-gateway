"""OpenAI-compatible gateway: POST /v1/chat/completions."""
import asyncio
import hashlib
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Literal

import litellm
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

load_dotenv()  # before importing providers, which reads env vars

from gateway import auth, cache, logging_db, metrics, redis_store  # noqa: E402
from gateway.providers import MODELS, build_router  # noqa: E402
from gateway.routing.router import route  # noqa: E402

# Reasoning models can write very long answers; keeps free-tier quota safe. Raise it for router_training.relabel_live.
MAX_TOKENS_CAP = int(os.getenv("MAX_TOKENS_CAP", "1024"))

log = logging.getLogger("gateway")
router = build_router()


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not auth.KEYS:
        log.warning("GATEWAY_KEYS not set: every request will get 401")
    await logging_db.connect()
    await redis_store.connect()
    try:
        await asyncio.to_thread(route, "warm up", 0.5)  # loads the models now, not during someone's first request
    except Exception:
        log.exception("router unavailable: model=auto will use strong")
    yield
    await redis_store.close()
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


@app.get("/metrics")
def prometheus_metrics():
    # Unauthenticated: the public proxy (Caddyfile) must not forward it.
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatRequest, request: Request, response: Response,
                           authorization: str | None = Header(None), x_quality: float = Header(0.5, ge=0, le=1)):
    request_id = uuid.uuid4()
    t0 = time.perf_counter()
    row = {"request_id": request_id, "requested_model": req.model, "status": 500}  # 500 until proven otherwise
    try:
        body = await _handle(req, row, authorization, x_quality, request.client.host)
        row["status"] = 200
    except HTTPException as e:
        row["status"] = e.status_code
        e.headers = {**(e.headers or {}), "X-Request-ID": str(request_id)}
        raise
    finally:
        row["latency_total_ms"] = (time.perf_counter() - t0) * 1000
        metrics.observe(row)
        await logging_db.write(row)
    response.headers["X-Request-ID"] = str(request_id)
    response.headers["X-Cache"] = row["cache_status"]
    response.headers["X-Chosen-Model"] = row["chosen_model"]  # the model that answered, after routing and fallbacks
    return body


async def _handle(req: ChatRequest, row: dict, authorization: str | None, quality: float, ip: str) -> dict:
    """Auth and limits, then cache, then routing and the provider call."""
    key_id = row["api_key_id"] = auth.key_id_for(authorization)
    if key_id is None:
        row["error_type"] = "unauthorized"
        raise HTTPException(401, "invalid or missing API key", headers={"WWW-Authenticate": "Bearer"})
    try:
        limit_error = await auth.check_limits(key_id, ip)
    except Exception as e:  # fail closed: without Redis we can't enforce limits or budgets
        row["error_type"] = "limits_unavailable"
        log.exception("rate limit check failed")
        raise HTTPException(503, "rate limiter unavailable") from e
    if limit_error:
        row["error_type"] = limit_error
        raise HTTPException(429, limit_error.replace("_", " "))

    row["conversation_id"] = _conversation_id(key_id, req)
    request = req.model_dump()
    if req.model == "auto":
        request["quality"] = quality  # a cheap answer must not be served to someone asking for quality
    cache_key = cache.key_for(request)
    hit = await cache.get(cache_key)
    if hit:
        row.update(cache_status="exact", chosen_model=hit["chosen_model"], cost_usd=0.0)
        return hit["body"]
    semantic = await cache.semantic(key_id, request)
    hit = semantic and await semantic.get()
    if hit:
        row.update(cache_status="semantic", chosen_model=hit["chosen_model"], cost_usd=0.0)
        return hit["body"]
    row["cache_status"] = "miss"
    body = (await _complete(req, row, quality)).model_dump()
    if not row["fallback_used"]:  # a stand-in's answer must not outlive the outage
        await cache.put(cache_key, {"chosen_model": row["chosen_model"], "body": body})
        if semantic:
            await semantic.put(cache_key)
    await auth.add_spend(key_id, row.get("cost_usd") or 0.0)
    return body


def _first_user_message(req: ChatRequest) -> tuple[int, str]:
    """Position and text of the message a conversation is routed on."""
    for i, m in enumerate(req.messages):
        if m.role == "user":
            if isinstance(m.content, list):  # OpenAI content parts: keep the text ones
                return i, " ".join(str(p.get("text", "")) for p in m.content if isinstance(p, dict))
            return i, m.content or ""
    return 0, ""


def _conversation_id(key_id: str, req: ChatRequest) -> str:
    """Same for every turn, since clients resend the history. Two chats with an identical opening share one."""
    opening = [m.model_dump() for m in req.messages[:_first_user_message(req)[0] + 1]]
    return hashlib.sha256(f"{key_id}:{opening}".encode()).hexdigest()[:16]


async def _route(req: ChatRequest, row: dict, quality: float) -> str:
    """Pick a model for model="auto". Always from the first user message, so a conversation stays on one model."""
    t = time.perf_counter()
    try:
        decision = await asyncio.to_thread(route, _first_user_message(req)[1], quality)
    except Exception:  # routing saves money; it must never cost an answer
        log.exception("routing failed; using strong")
        return "strong"
    row["router_overhead_ms"] = (time.perf_counter() - t) * 1000
    model = decision.pop("model")
    row.update(decision)
    return model


async def _complete(req: ChatRequest, row: dict, quality: float):
    """Validate, call the provider, and fill the log row as facts become known."""
    if req.model != "auto" and req.model not in MODELS:
        row["error_type"] = "unknown_model"
        raise HTTPException(400, f"unknown model {req.model!r}; use one of {['auto', *sorted(MODELS)]}")
    if req.stream:
        row["error_type"] = "stream_unsupported"
        raise HTTPException(400, "streaming is not supported yet")

    name = row["routed_model"] = await _route(req, row, quality) if req.model == "auto" else req.model
    row["chosen_model"] = MODELS[name]["model"]
    t = time.perf_counter()
    try:
        resp = await router.acompletion(
            model=name,
            messages=[m.model_dump(exclude_none=True) for m in req.messages],
            max_tokens=min(req.max_tokens or MAX_TOKENS_CAP, MAX_TOKENS_CAP),
            temperature=req.temperature,
        )
    except Exception as e:
        # Full details go to the server log only: provider errors contain tracebacks and internal paths.
        row["error_type"] = type(e).__name__
        row["provider_error"] = True
        log.exception("provider error for %s", name)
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
