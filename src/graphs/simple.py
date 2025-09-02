from __future__ import annotations

import os
from typing import Any, AsyncGenerator, Dict, List, Optional, Literal
from ..openai_schema import ChatMessage, ToolSpec
from .base import Engine

try:
    # OpenAI Python SDK v1
    from openai import AsyncOpenAI  # type: ignore
except Exception:  # pragma: no cover - fallback for environments without openai installed yet
    AsyncOpenAI = None  # type: ignore


class SimpleEngine(Engine):
    """Minimal OpenAI-compatible chat engine for OpenWebUI.

    - Forwards `tools` and `tool_choice` to OpenAI.
    - If the model emits tool_calls, returns them with finish_reason="tool_calls".
    - Non-stream uses Chat Completions; stream yields full text once or tool_calls then finish.
    """

    def __init__(self, model: str, api_key: str | None = None):
        requested = (model or "").strip()
        if not requested:
            raise ValueError("model is required")
        self.model = requested
        super().__init__(self.model, api_key)

        # Lazy client init to avoid import issues when not needed
        # If an explicit api_key is provided (e.g., via Authorization header), use it.
        # Otherwise, fall back to env var (supports .env when loaded by app).
        api_key = api_key or os.getenv("OPENAI_API_KEY")
        if AsyncOpenAI is None:
            raise RuntimeError(
                "openai package not available. Please install 'openai>=1.0' or keep langchain-openai dependency."
            )
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is required for SimpleEngine")
        self._client = AsyncOpenAI(api_key=api_key)

    def _to_openai_messages(self,
                            messages: List[ChatMessage],
                            ) -> List[Dict[str, str]]:
        out: List[Dict[str, str]] = []
        for m in messages:
            # pydantic model: src/adapters/openai_schema.ChatMessage
            role = getattr(m, "role", None) or "user"
            content = getattr(m, "content", None) or ""
            if role not in ("system", "user", "assistant"):
                # Skip tool messages in simple mode
                continue
            out.append({"role": role, "content": content})
        return out

    async def run(self,
                  messages:List[ChatMessage],
                  tools:Optional[List[ToolSpec]]=None,
                  tool_choice:Optional[Literal["auto", "none"]]=None,
                  ) -> Dict[str, Any]:
        oai_msgs = self._to_openai_messages(messages)
        kwargs: Dict[str, Any] = {"model": self.model,
                                  "messages": oai_msgs,
                                  "stream": False,
                                  }
        if tools:
            # Ensure plain dicts for OpenAI client
            try:
                kwargs["tools"] = [t.model_dump() for t in tools]  # pydantic models -> dict
            except Exception:
                kwargs["tools"] = tools  # already dict-like
            # Only forward tool_choice when tools are present (OpenAI requirement)
            if tool_choice is not None:
                kwargs["tool_choice"] = tool_choice

        resp = await self._client.chat.completions.create(**kwargs)

        choice = resp.choices[0]
        msg = choice.message
        finish = choice.finish_reason or "stop"

        usage = resp.usage
        usage_dict = {
            "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
            "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
            "total_tokens": getattr(usage, "total_tokens", 0) or 0,
        } if usage else {}

        # If tool calls present, return tool_calls result instead of text
        tc_out: List[Dict[str, Any]] = []
        tool_calls = getattr(msg, "tool_calls", None)
        if tool_calls:
            for tc in tool_calls:
                func = getattr(tc, "function", None)
                tc_out.append(
                    {
                        "id": getattr(tc, "id", None),
                        "type": "function",
                        "function": {
                            "name": getattr(func, "name", None) if func else None,
                            "arguments": getattr(func, "arguments", None) if func else None,
                        },
                    }
                )
        if tc_out:
            return {"tool_calls": tc_out, "finish_reason": finish or "tool_calls", "usage": usage_dict}

        text = msg.content or ""
        return {"content": text, "finish_reason": finish, "usage": usage_dict}

    async def run_stream(
        self,
        messages: List[ChatMessage],
        tools: Optional[List[ToolSpec]] = None,
        tool_choice: Optional[Literal["auto", "none"]] = None,
        timeout_s: Optional[int] = None,  # ignored here; caller handles timeouts
    ) -> AsyncGenerator[Dict[str, Any], None]:
        # Minimal approach: call non-stream, then yield as OpenAI-style chunks.
        result = await self.run(messages=messages,
                                tools=tools,
                                tool_choice=tool_choice,
                                )
        if "tool_calls" in result:
            yield {"tool_calls": result["tool_calls"]}
            yield {"finish_reason": result.get("finish_reason", "tool_calls")}
            return
        if result.get("content"):
            yield {"delta_content": result["content"]}
        yield {"finish_reason": result.get("finish_reason", "stop")}
