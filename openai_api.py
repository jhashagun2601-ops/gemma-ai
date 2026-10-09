"""Shared OpenAI-compatible shim for the Gemma 4 abliterated Spaces.

Both Spaces (12B, 31B) run the same server shape: a FastAPI app exposing
``/v1/chat/completions`` + ``/v1/models``, with the Gradio chat UI mounted at ``/``
so the existing browser UI keeps working.

Why a shim at all: the Spaces generate with ``transformers`` on ZeroGPU, which
speaks no HTTP protocol. Open WebUI (and most other clients) speak the OpenAI API.
This module is the translation layer, and nothing else -- all model/generation
logic lives in the calling ``app.py``.

Import order matters: ``app.py`` must ``import spaces`` *before* torch, so this
module deliberately imports no torch at module scope.
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Iterator, Literal

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field


# --------------------------------------------------------------------------- #
# Request / response models
# --------------------------------------------------------------------------- #
class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str | list[dict] | None = None


class ChatCompletionRequest(BaseModel):
    model: str | None = None
    messages: list[ChatMessage]
    max_tokens: int | None = Field(default=None, ge=1, le=8192)
    max_completion_tokens: int | None = Field(default=None, ge=1, le=8192)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    top_k: int | None = Field(default=None, ge=0, le=200)
    repetition_penalty: float | None = Field(default=None, ge=1.0, le=2.0)
    stream: bool = False
    stop: str | list[str] | None = None
    # Accepted and ignored, so clients that always send these don't 422.
    frequency_penalty: float | None = None
    presence_penalty: float | None = None
    seed: int | None = None
    n: int | None = None
    user: str | None = None

    def resolved_max_tokens(self, default: int) -> int:
        """OpenAI renamed max_tokens -> max_completion_tokens; accept either."""
        return self.max_completion_tokens or self.max_tokens or default


def _flatten(content: str | list[dict] | None) -> str:
    """Collapse OpenAI's content (string or multimodal block list) to text.

    This shim serves text only; image/audio blocks are ignored rather than
    raising, so a client that attaches an image still gets a text reply instead
    of a hard failure.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts = []
    for block in content:
        if isinstance(block, dict):
            if block.get("type") == "text":
                parts.append(block.get("text") or "")
            elif isinstance(block.get("text"), str):
                parts.append(block["text"])
        elif isinstance(block, str):
            parts.append(block)
    return "".join(parts)


def to_messages(req: ChatCompletionRequest) -> list[dict]:
    """OpenAI request -> the ``messages`` list our generate() expects."""
    out = []
    for m in req.messages:
        out.append({"role": m.role, "content": _flatten(m.content)})
    return out


# --------------------------------------------------------------------------- #
# Response builders
# --------------------------------------------------------------------------- #
def _chunk(cid: str, model: str, delta: dict, finish: str | None = None) -> str:
    payload = {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    return f"data: {json.dumps(payload)}\n\n"


def completion_response(cid: str, model: str, text: str, finish: str = "stop") -> dict:
    return {
        "id": cid,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": finish,
            }
        ],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


def add_openai_routes(
    app: FastAPI,
    *,
    model_id: str,
    generate_fn,
    default_max_tokens: int = 1000,
    default_temperature: float = 1.0,
    default_top_p: float = 0.95,
    default_top_k: int = 64,
    default_repetition_penalty: float = 1.0,
) -> None:
    """Register OpenAI-compatible routes on ``app``.

    Args:
        app: the FastAPI application (a plain ``FastAPI()``; Gradio gets mounted
            onto it separately).
        model_id: string reported by ``/v1/models`` and echoed in responses.
        generate_fn: ``generate_fn(messages, max_new_tokens, temperature, top_p,
            top_k, repetition_penalty) -> Iterator[str]``. A generator yielding
            incremental text; the non-streaming path just concatenates it.
    """
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/v1/models")
    def list_models() -> dict:
        return {
            "object": "list",
            "data": [
                {
                    "id": model_id,
                    "object": "model",
                    "created": 1700000000,
                    "owned_by": "huggingface",
                }
            ],
        }

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model": model_id}

    @app.post("/v1/chat/completions")
    def chat_completions(req: ChatCompletionRequest):
        model_name = req.model or model_id
        cid = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        kwargs = dict(
            messages=to_messages(req),
            max_new_tokens=req.resolved_max_tokens(default_max_tokens),
            temperature=req.temperature if req.temperature is not None else default_temperature,
            top_p=req.top_p if req.top_p is not None else default_top_p,
            top_k=req.top_k if req.top_k is not None else default_top_k,
            repetition_penalty=(
                req.repetition_penalty
                if req.repetition_penalty is not None
                else default_repetition_penalty
            ),
        )

        if not req.stream:
            text = "".join(generate_fn(**kwargs))
            return completion_response(cid, model_name, text)

        def event_stream() -> Iterator[str]:
            # Opening role delta, so clients that key off the first chunk work.
            yield _chunk(cid, model_name, {"role": "assistant", "content": ""})
            for piece in generate_fn(**kwargs):
                if piece:
                    yield _chunk(cid, model_name, {"content": piece})
            yield _chunk(cid, model_name, {}, finish="stop")
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
