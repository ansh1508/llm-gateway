"""OpenAI-compatible gateway: POST /v1/chat/completions."""
import logging
from typing import Literal

import litellm
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

load_dotenv()  # before importing providers, which reads env vars

from gateway.providers import MODELS, build_router  # noqa: E402

MAX_TOKENS_CAP = 1024  # reasoning models can write very long answers; keeps free-tier quota safe

log = logging.getLogger("gateway")
app = FastAPI(title="llm-gateway")
router = build_router()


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
async def chat_completions(req: ChatRequest):
    if req.model not in MODELS:
        raise HTTPException(400, f"unknown model {req.model!r}; use one of {sorted(MODELS)}")
    if req.stream:
        raise HTTPException(400, "streaming is not supported yet")
    try:
        resp = await router.acompletion(
            model=req.model,
            messages=[m.model_dump(exclude_none=True) for m in req.messages],
            max_tokens=min(req.max_tokens or MAX_TOKENS_CAP, MAX_TOKENS_CAP),
            temperature=req.temperature,
        )
    # Full details go to the server log only: provider errors contain tracebacks and internal paths.
    except litellm.Timeout as e:
        log.exception("provider timeout for %s", req.model)
        raise HTTPException(504, "provider timeout") from e
    except litellm.RateLimitError as e:
        log.exception("provider rate limit for %s", req.model)
        raise HTTPException(429, "provider rate limit") from e
    except Exception as e:  # any other provider failure is the upstream's fault, not the client's
        log.exception("provider error for %s", req.model)
        raise HTTPException(502, f"provider error: {type(e).__name__}") from e
    return resp.model_dump()
