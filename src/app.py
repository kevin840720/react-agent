from __future__ import annotations

import asyncio
import json
import os
import time
from typing import AsyncGenerator, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

# Local modules
from .config import settings
from .logging.logger import get_logger
from .adapters.openai_schema import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionChunk,
    ChatMessage,
    ModelCard,
)
from .adapters.sse import format_sse
from .graph.builder import ReActEngine, BuildOptions
from .observability.langsmith import tracer


logger = get_logger(__name__)


app = FastAPI(title="React Agent API", version="0.2")


@app.get("/v1/models")
async def list_models() -> Dict[str, List[ModelCard]]:
    models = [
        ModelCard(id="react", object="model"),
        ModelCard(id="react-quality", object="model"),
    ]
    return {"data": [m.model_dump() for m in models]}


async def run_completion(req:ChatCompletionRequest,
                         request_id:str,
                         deadline_s:int,
                         ) -> ChatCompletionResponse:
    start = time.time()

    # Build ReAct engine (LangGraph if available, otherwise a stub)
    engine = ReActEngine(BuildOptions(model=req.model))

    with tracer.trace(
        name="chat.completions",
        tags={
            "user_id": req.user or "anonymous",
            "session_id": req.session_id or "default",
            "model_id": req.model,
        },
    ) as t:
        try:
            with tracer.span("reasoning"):
                result = await asyncio.wait_for(
                    engine.run(messages=req.messages, tools=req.tools, tool_choice=req.tool_choice),
                    timeout=deadline_s,
                )

            with tracer.span("formatting"):
                response = ChatCompletionResponse.from_engine_result(
                    request=req, result=result
                )

        except asyncio.TimeoutError:
            t.error = True
            raise HTTPException(status_code=504, detail="Request timed out")
        except Exception as e:
            t.error = True
            logger.exception("/v1/chat/completions failed: %s", e)
            raise HTTPException(status_code=500, detail="Internal server error")

    elapsed = time.time() - start
    if elapsed > 15:
        tracer.tag("slow_request", True)

    return response


async def stream_completion(req:ChatCompletionRequest,
                            request_id:str,
                            deadline_s:int,
                            ) -> StreamingResponse:
    engine = ReActEngine(BuildOptions(model=req.model))

    async def event_gen() -> AsyncGenerator[bytes, None]:
        started = time.time()
        with tracer.trace(
            name="chat.completions.stream",
            tags={
                "user_id": req.user or "anonymous",
                "session_id": req.session_id or "default",
                "model_id": req.model,
            },
        ) as t:
            try:
                async for chunk in engine.run_stream(
                    messages=req.messages, tools=req.tools, tool_choice=req.tool_choice, timeout_s=deadline_s
                ):
                    with tracer.span("stream_chunk"):
                        payload = ChatCompletionChunk.from_engine_chunk(
                            request=req, chunk=chunk
                        )
                        yield format_sse(payload.json())
                yield format_sse("[DONE]")
            except asyncio.TimeoutError:
                t.error = True
                yield format_sse(json.dumps({"error": {"message": "timeout"}}))
            except Exception as e:
                t.error = True
                logger.exception("streaming failed: %s", e)
                yield format_sse(json.dumps({"error": {"message": "internal error"}}))
            finally:
                elapsed = time.time() - started
                if elapsed > 15:
                    tracer.tag("slow_request", True)

    return StreamingResponse(event_gen(), media_type="text/event-stream")


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON body")

    try:
        req = ChatCompletionRequest.parse_obj(body)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid request: {e}")

    request_id = request.headers.get("x-request-id", "")
    deadline_s = min(settings.REQUEST_TIMEOUT, 60)

    if req.stream:
        return await stream_completion(req, request_id, deadline_s)
    else:
        resp = await run_completion(req, request_id, deadline_s)
        return JSONResponse(resp.dict())
