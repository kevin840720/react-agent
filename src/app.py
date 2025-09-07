from __future__ import annotations

from typing import Any, AsyncGenerator, Dict, List, Optional
import re

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse
from dotenv import load_dotenv
from logging_.logger import get_logger
from openai_schema import (
    ModelCard,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionChunk,
)

logger = get_logger(__name__)

from fastapi.middleware.cors import CORSMiddleware

# ============================== MCPS Management ==============================
from adapters.mcp import MCPAdapter

# 已註冊的 MCP 伺服器清單
MCP_SERVERS = {
    # "duckduckgo": { 
    #     "command": "docker",
    #     # Make sure to update to the full absolute path to your math_server.py file
    #     "args": ["run", "-i", "--rm", "mcp/duckduckgo"],
    #     "transport": "stdio",
    # },
    "japanese_rag": {
        "url": "http://localhost:56481/mcp",
        "transport": "streamable_http",
    },
}
MCP_INSTANCE = MCPAdapter(servers=MCP_SERVERS) if MCPAdapter else None
# ============================================================================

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
        "http://0.0.0.0:8080",
        "http://localhost:8080",
        "http://127.0.0.1:8080",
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
        ModelCard(id="simple-gpt-4o", object="model"),
        ModelCard(id="react-gpt-4.1", object="model"),
        ModelCard(id="simple-gpt-4.1", object="model"),
    ]
    return {"data": [m.model_dump() for m in models]}


# ============================== Simple Chat Completions ==============================
# Lightweight in-memory session history (per session_id)
_SESSIONS: Dict[str, List[Dict[str, Any]]] = {}


def _resolve_model(model_id: str) -> str:
    """Strip registered engine prefix: <prefix>-<provider-model> -> <provider-model>."""
    try:
        prefixes = list(ENGINE_REGISTRY.keys())
    except Exception:
        prefixes = ["simple", "react"]
    for p in prefixes:
        tag = f"{p}-"
        if model_id.startswith(tag):
            return model_id[len(tag):]
    return model_id


async def _run_simple_agent(req:ChatCompletionRequest) -> Dict[str,Any]:
    """Run a single-turn simple agent with a built-in tool.

    Returns engine result dict: { content, finish_reason, usage?, tool_calls? }
    """
    try:
        from graphs.simple import SimpleEngine
    except Exception as e:  # pragma: no cover
        logger.exception("Failed to import SimpleAgent")
        raise HTTPException(status_code=500, detail=f"Agent load failed: {e}")

    model_name = _resolve_model(req.model)

    # Maintain very light session memory (append-only, not required by agent)
    if req.session_id:
        hist = _SESSIONS.setdefault(req.session_id, [])
        hist.extend([m.model_dump() for m in req.messages])

    # Take last user content as the current input; OpenWebUI usually sends the window.
    last_user = next((m for m in reversed(req.messages) if m.role == "user" and m.content), None)
    if not last_user:
        raise HTTPException(status_code=400, detail="No user message content provided")

    agent = SimpleEngine(model_name=model_name, mcp_adapter=MCP_INSTANCE)
    # Execute tools server-side and produce a final answer string
    result_text, tool_events = await agent.arun_with_events(last_user.content)

    # For MVP, emit tool_calls-like hint for UI (non-standard visualization)
    tool_calls = [
        {
            "id": ev["id"],
            "type": "function",
            "function": {"name": ev["name"], "arguments": ev.get("arguments_json", "{}")},
        }
        for ev in tool_events
        if ev.get("phase") == "start"
    ]

    return {
        "content": result_text,
        "finish_reason": "stop",
        "tool_calls": tool_calls or None,
        "usage": {
            # Minimal placeholders; can be filled by provider telemetry later
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        },
    }


async def _stream_simple_agent(req:ChatCompletionRequest) -> AsyncGenerator[bytes,None]:
    """SSE stream: emit assistant deltas; include pseudo-lines for tools."""
    try:
        from graphs.simple import SimpleEngine
    except Exception as e:  # pragma: no cover
        logger.exception("Failed to import SimpleAgent")
        yield b"data: {\"error\": \"Agent load failed\"}\n\n"
        return

    model_name = _resolve_model(req.model)

    if req.session_id:
        hist = _SESSIONS.setdefault(req.session_id, [])
        hist.extend([m.model_dump() for m in req.messages])

    last_user = next((m for m in reversed(req.messages) if m.role == "user" and m.content), None)
    if not last_user:
        yield b"data: {\"error\": \"No user message\"}\n\n"
        yield b"data: [DONE]\n\n"
        return

    agent = SimpleEngine(model_name=model_name, mcp_adapter=MCP_INSTANCE)

    async for ev in agent.astream_events(last_user.content):
        if ev["type"] == "delta":
            chunk = ChatCompletionChunk.from_engine_chunk(req, {"delta_content": ev["text"]})
            yield f"data: {chunk.model_dump_json()}\n\n".encode()
        elif ev["type"] == "tool_start":
            # Represent tool call start as a tool_calls delta (best-effort for UI)
            tool_delta = {
                "tool_calls": [
                    {
                        "id": ev["id"],
                        "function": {"name": ev["name"], "arguments": ev.get("arguments_json", "{}")},
                    }
                ]
            }
            chunk = ChatCompletionChunk.from_engine_chunk(req, tool_delta)
            yield f"data: {chunk.model_dump_json()}\n\n".encode()
        elif ev["type"] == "finish":
            chunk = ChatCompletionChunk.from_engine_chunk(req, {"finish_reason": "stop"})
            yield f"data: {chunk.model_dump_json()}\n\n".encode()
            if req.stream_options and req.stream_options.include_usage:
                usage_chunk = ChatCompletionChunk.from_engine_chunk(req, {"usage": {}})
                yield f"data: {usage_chunk.model_dump_json()}\n\n".encode()
            break

    yield b"data: [DONE]\n\n"

 
# ============================== ReAct (LangGraph) Chat ==============================
async def _run_react_agent(req:ChatCompletionRequest) -> Dict[str,Any]:
    try:
        from graphs.react import ReActEngine
    except Exception as e:  # pragma: no cover
        logger.exception("Failed to import ReActEngine")
        raise HTTPException(status_code=500, detail=f"Agent load failed: {e}")

    model_name = _resolve_model(req.model)

    if req.session_id:
        hist = _SESSIONS.setdefault(req.session_id, [])
        hist.extend([m.model_dump() for m in req.messages])

    last_user = next((m for m in reversed(req.messages) if m.role == "user" and m.content), None)
    if not last_user:
        raise HTTPException(status_code=400, detail="No user message content provided")

    agent = ReActEngine(model_name=model_name, mcp_adapter=MCP_INSTANCE)
    result_text, tool_events = await agent.arun_with_events(last_user.content)

    tool_calls = [
        {
            "id": ev["id"],
            "type": "function",
            "function": {"name": ev["name"], "arguments": ev.get("arguments_json", "{}")},
        }
        for ev in tool_events
        if ev.get("phase") == "start"
    ]

    return {
        "content": result_text,
        "finish_reason": "stop",
        "tool_calls": tool_calls or None,
        "usage": {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        },
    }


async def _stream_react_agent(req:ChatCompletionRequest) -> AsyncGenerator[bytes,None]:
    try:
        from graphs.react import ReActEngine
    except Exception as e:  # pragma: no cover
        logger.exception("Failed to import ReActEngine")
        yield b"data: {\"error\": \"Agent load failed\"}\n\n"
        return

    model_name = _resolve_model(req.model)

    if req.session_id:
        hist = _SESSIONS.setdefault(req.session_id, [])
        hist.extend([m.model_dump() for m in req.messages])

    last_user = next((m for m in reversed(req.messages) if m.role == "user" and m.content), None)
    if not last_user:
        yield b"data: {\"error\": \"No user message\"}\n\n"
        yield b"data: [DONE]\n\n"
        return

    agent = ReActEngine(model_name=model_name, mcp_adapter=MCP_INSTANCE)

    async for ev in agent.astream_events(last_user.content):
        if ev["type"] == "delta":
            chunk = ChatCompletionChunk.from_engine_chunk(req, {"delta_content": ev["text"]})
            yield f"data: {chunk.model_dump_json()}\n\n".encode()
        elif ev["type"] == "tool_start":
            tool_delta = {
                "tool_calls": [
                    {
                        "id": ev["id"],
                        "function": {"name": ev["name"], "arguments": ev.get("arguments_json", "{}")},
                    }
                ]
            }
            chunk = ChatCompletionChunk.from_engine_chunk(req, tool_delta)
            yield f"data: {chunk.model_dump_json()}\n\n".encode()
        elif ev["type"] == "finish":
            chunk = ChatCompletionChunk.from_engine_chunk(req, {"finish_reason": "stop"})
            yield f"data: {chunk.model_dump_json()}\n\n".encode()
            if req.stream_options and req.stream_options.include_usage:
                usage_chunk = ChatCompletionChunk.from_engine_chunk(req, {"usage": {}})
                yield f"data: {usage_chunk.model_dump_json()}\n\n".encode()
            break

    yield b"data: [DONE]\n\n"


# ============================== Engine Register ==============================
# 將可用引擎以 prefix 註冊，新增引擎時在此加入一行即可。
from graphs.simple import SimpleEngine
from graphs.react import ReActEngine
from graphs.types import ChatPayload, Message

ENGINE_REGISTRY:Dict[str,Any] = {
    "simple": SimpleEngine,
    "react": ReActEngine,
}


def _parse_model_to_engine(model_id:str) -> tuple[str,str]:
    """傳回 (provider_model, engine_prefix)。

    - 支援 simple-*, react-*
    - 若是原生 provider id（如 gpt-4o），預設走 simple 引擎
    """
    prefix = r"|".join(ENGINE_REGISTRY.keys())
    regex = re.match(fr"^({prefix})-(.+)$", model_id)
    if regex:
        return regex.group(2), regex.group(1)
    raise HTTPException(status_code=400,
                        detail=f"Unknown model: {model_id}",
                        )


def _create_engine(engine_prefix:str, provider_model:str):
    cls = ENGINE_REGISTRY.get(engine_prefix)
    if not cls:
        raise HTTPException(status_code=400,
                            detail=f"Unsupported engine: {engine_prefix}",
                            )
    return cls(model_name=provider_model,
               mcp_adapter=MCP_INSTANCE,
               )


async def _run_engine(req:ChatCompletionRequest,
                      engine:any,
                      ) -> Dict[str,Any]:
    if req.session_id:
        hist = _SESSIONS.setdefault(req.session_id, [])
        hist.extend([_.model_dump() for _ in req.messages])
    msgs = [Message(role=m.role, content=m.content) for m in req.messages if m.content]
    if not msgs:
        raise HTTPException(status_code=400,
                            detail="No user message content provided",
                            )
    result_text, tool_events = await engine.arun_with_events(ChatPayload(messages=msgs))
    tool_calls = [
        {
            "id": ev["id"],
            "type": "function",
            "function": {"name": ev["name"], "arguments": ev.get("arguments_json", "{}")},
        }
        for ev in tool_events
        if ev.get("phase") == "start"
    ] or None
    return {
        "content": result_text,
        "finish_reason": "stop",
        "tool_calls": tool_calls,
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


async def _stream_engine(req:ChatCompletionRequest, engine:any) -> AsyncGenerator[bytes,None]:
    if req.session_id:
        hist = _SESSIONS.setdefault(req.session_id, [])
        hist.extend([m.model_dump() for m in req.messages])
    msgs = [Message(role=m.role, content=m.content) for m in req.messages if m.content]
    if not msgs:
        yield b"data: {\"error\": \"No user message\"}\n\n"
        yield b"data: [DONE]\n\n"
        return
    async for ev in engine.astream_events(ChatPayload(messages=msgs)):
        if ev["type"] == "delta":
            chunk = ChatCompletionChunk.from_engine_chunk(req, {"delta_content": ev["text"]})
            yield f"data: {chunk.model_dump_json()}\n\n".encode()
        elif ev["type"] == "tool_start":
            tool_delta = {
                "tool_calls": [
                    {
                        "id": ev["id"],
                        "function": {"name": ev["name"], "arguments": ev.get("arguments_json", "{}")},
                    }
                ]
            }
            chunk = ChatCompletionChunk.from_engine_chunk(req, tool_delta)
            yield f"data: {chunk.model_dump_json()}\n\n".encode()
        elif ev["type"] == "finish":
            chunk = ChatCompletionChunk.from_engine_chunk(req, {"finish_reason": "stop"})
            yield f"data: {chunk.model_dump_json()}\n\n".encode()
            if req.stream_options and req.stream_options.include_usage:
                usage_chunk = ChatCompletionChunk.from_engine_chunk(req, {"usage": {}})
                yield f"data: {usage_chunk.model_dump_json()}\n\n".encode()
            break
    yield b"data: [DONE]\n\n"


@app.post("/v1/chat/completions")
async def chat_completions(body:ChatCompletionRequest):
    """OpenAI-compatible Chat Completions.

    - Default stream via SSE if body.stream=true, else JSON.
    - Server executes tools internally via registered engine (simple/react).
    """
    provider_model, prefix = _parse_model_to_engine(body.model)
    engine = _create_engine(prefix, provider_model)

    if body.stream:
        return StreamingResponse(_stream_engine(body, engine),
                                 media_type="text/event-stream",
                                 )
    else:
        result = await _run_engine(body, engine)
        resp = ChatCompletionResponse.from_engine_result(body, result)
        return JSONResponse(content=resp.model_dump())


if __name__ == "__main__":
    import os
    import uvicorn

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "58000"))
    uvicorn.run(app, host=host, port=port)
