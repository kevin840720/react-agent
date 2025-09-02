from __future__ import annotations

import asyncio
import json
import os
import time
from typing import AsyncGenerator, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
from dotenv import load_dotenv

# Local modules
from .config import settings
from .logging.logger import get_logger
from .openai_schema import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionChunk,
    ChatMessage,
    ModelCard,
)
from .adapters.sse import format_sse
from .graphs.simple import SimpleEngine
from .graphs.react import ReActEngine
from .graphs.base import Engine
from .observability.langsmith import tracer


logger = get_logger(__name__)

from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="React Agent API", version="0.2")

# Load environment variables from .env if present
load_dotenv()

# CORS：瀏覽器有「同源政策」這道安全規則。
# 當前端網頁的 JS 要呼叫不同來源 (不同 IP/port/網域) 的 API 時，瀏覽器會先自動送出一個 OPTIONS 預檢請求，詢問 API：「這個跨來源的請求可以嗎？」。
# 伺服器在回應裡若帶有 Access-Control-Allow-* 標頭，就代表後端 API 明確允許某些來源的請求，並把這個結果告訴瀏覽器，
# 瀏覽器確認允許後，才會真的放行後續的 GET/POST 請求。
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://0.0.0.0:3000",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://172.17.5.11:3000",
    ],              # 或改成你的 WebUI 網域列表
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
    allow_credentials=False,          # 需要跨域帶 cookie 再改 True
    max_age=86400,                    # 預檢快取 1 天
)

@app.get("/v1/models")
async def list_models() -> Dict[str, List[ModelCard]]:
    # Minimal list for OpenWebUI (use real OpenAI IDs)
    models = [
        ModelCard(id="react-gpt-4o", object="model"),
        ModelCard(id="react-gpt-4o-mini", object="model"),
        ModelCard(id="react-gpt-4.1", object="model"),
        ModelCard(id="react-gpt-4.1-mini", object="model"),
    ]
    return {"data": [m.model_dump() for m in models]}


def _build_engine(model: str, api_key: Optional[str]) -> Engine:
    m = (model or "").strip()
    if m.startswith("react-"):
        # Strip prefix and pass real model to ReActEngine
        return ReActEngine(model=m[len("react-"):], api_key=api_key)
    if m.startswith("simple-"):
        # Strip prefix for cleanliness; SimpleEngine also accepts raw model
        return SimpleEngine(model=m[len("simple-"):], api_key=api_key)
    # Fallback to SimpleEngine with provided model
    return SimpleEngine(model=m, api_key=api_key)


async def run_completion(req: ChatCompletionRequest,
                         request_id: str,
                         deadline_s: int,
                         api_key: Optional[str] = None,
                         ) -> ChatCompletionResponse:
    start = time.time()

    # Build minimal engine (simple OpenAI passthrough)
    engine = _build_engine(req.model, api_key)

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
                    engine.run(messages=req.messages,
                               tools=req.tools,
                               tool_choice=req.tool_choice,
                               ),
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


async def stream_completion(req: ChatCompletionRequest,
                            request_id: str,
                            deadline_s: int,
                            api_key: Optional[str] = None,
                            ) -> StreamingResponse:
    engine = _build_engine(req.model, api_key)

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
                # 若要求包含 usage，於結束前補一個 usage chunk（choices 可為空）
                if getattr(req, "stream_options", None) and getattr(req.stream_options, "include_usage", False):
                    usage_chunk = ChatCompletionChunk.from_engine_chunk(
                        request=req,
                        chunk={
                            "usage": {
                                "prompt_tokens": 0,
                                "completion_tokens": 0,
                                "total_tokens": 0,
                            }
                        },
                    )
                    yield format_sse(usage_chunk.json())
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
    print("method =", request.method, flush=True)
    print("url =", request.url, flush=True)
    print("headers =", dict(request.headers), flush=True)
    body = await request.json()
    print("body =", body, flush=True)
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400,
                            detail="Invalid JSON body",
                            )

    try:
        req = ChatCompletionRequest.model_validate(body)
    except Exception as e:
        raise HTTPException(status_code=400,
                            detail=f"Invalid request: {e}",
                            )

    request_id = request.headers.get("x-request-id", "")
    # Prefer Authorization: Bearer <token> for API key; fallback to .env loaded above
    def _extract_bearer_token(req:Request) -> Optional[str]:
        auth = req.headers.get("authorization") or req.headers.get("Authorization")
        if not auth:
            return None
        parts = auth.split()
        if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1]:
            return parts[1]
        # If header provided without Bearer scheme, accept raw token
        if len(parts) == 1 and parts[0] and parts[0].lower() != "bearer":
            return parts[0]
        return None

    api_key = _extract_bearer_token(request)
    deadline_s = min(settings.REQUEST_TIMEOUT, 60)

    if req.stream:
        return await stream_completion(req,
                                       request_id,
                                       deadline_s,
                                       api_key,
                                       )
    else:
        resp = await run_completion(req,
                                    request_id,
                                    deadline_s,
                                    api_key,
                                    )
        return JSONResponse(resp.model_dump())
