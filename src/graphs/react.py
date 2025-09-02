from __future__ import annotations

import json
import os
import uuid
from typing import Any, AsyncGenerator, Dict, List, Optional

from langgraph.prebuilt import create_react_agent
from langchain_openai import ChatOpenAI
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage, BaseMessage
from langchain_core.tools import Tool
from .base import Engine
from ..openai_schema import ChatMessage, ToolSpec


class ReActEngine(Engine):
    """ReAct reasoning engine using LangGraph, interrupted before tool execution.

    Behavior
    - Converts OpenAI-compatible messages to LangChain messages
    - Builds a ReAct agent (`create_react_agent`)
    - If tools are provided, compiles with `interrupt_before=["tools"]` to stop before tool execution
    - Emits OpenAI-compatible tool_calls or final text

    This mirrors the SimpleEngine interface for consistency.
    """

    def __init__(self,
                 model: str,
                 api_key: Optional[str] = None,
                 ):
        requested = (model or "").strip()
        if not requested:
            raise ValueError("model is required")
        self.model = requested
        super().__init__(self.model, api_key or os.getenv("OPENAI_API_KEY"))

    def _build_tools(self,
                     tools: Optional[List[Dict[str, Any]]],
                     ) -> List[Tool]:
        if not tools:
            return []
        built: List[Tool] = []
        for spec in tools:
            fn = spec.get("function", {}) if isinstance(spec, dict) else getattr(spec, "function", {})
            name = fn.get("name", "tool") if isinstance(fn, dict) else getattr(fn, "name", "tool")
            description = fn.get("description", "Frontend-executed tool") if isinstance(fn, dict) else getattr(fn, "description", "Frontend-executed tool")

            def _noop_tool(**kwargs):
                raise RuntimeError("Tool execution is handled by the frontend (MCP)")

            built.append(Tool(name=name, description=description, func=_noop_tool))
        return built

    def _build_graph(self,
                     tools: List[Tool],
                     ):
        # Pass api_key if provided (falls back to env otherwise)
        if self._api_key:
            llm = ChatOpenAI(model=self.model, streaming=True, api_key=self._api_key)
        else:
            llm = ChatOpenAI(model=self.model, streaming=True)

        if not tools:
            agent = create_react_agent(llm, tools)
            return agent
        agent = create_react_agent(llm, tools, interrupt_before=["tools"])  # interrupt before tools
        return agent

    def _oai_to_lc_messages(self,
                            messages: List[Any],
                            ) -> List[BaseMessage]:
        lc: List[BaseMessage] = []
        for m in messages:
            if isinstance(m, dict):
                role = m.get("role")
                content = m.get("content") or ""
                if role == "system":
                    lc.append(SystemMessage(content=content))
                elif role == "user":
                    lc.append(HumanMessage(content=content))
                elif role == "assistant":
                    ai = AIMessage(content=content)
                    if m.get("tool_calls"):
                        ai.tool_calls = [
                            {
                                "name": tc.get("function", {}).get("name"),
                                "args": json.loads(tc.get("function", {}).get("arguments") or "{}"),
                                "id": tc.get("id"),
                            }
                            for tc in m.get("tool_calls")
                        ]
                    lc.append(ai)
                elif role == "tool":
                    lc.append(ToolMessage(content=content, tool_call_id=m.get("tool_call_id") or ""))
            else:
                # Assume Pydantic ChatMessage
                role = getattr(m, "role", None)
                content = getattr(m, "content", None) or ""
                if role == "system":
                    lc.append(SystemMessage(content=content))
                elif role == "user":
                    lc.append(HumanMessage(content=content))
                elif role == "assistant":
                    ai = AIMessage(content=content)
                    tool_calls = getattr(m, "tool_calls", None)
                    if tool_calls:
                        ai.tool_calls = [
                            {
                                "name": getattr(tc.function, "name", None),
                                "args": json.loads(getattr(tc.function, "arguments", "{}") or "{}"),
                                "id": getattr(tc, "id", None),
                            }
                            for tc in tool_calls
                        ]
                    lc.append(ai)
                elif role == "tool":
                    lc.append(ToolMessage(content=content, tool_call_id=getattr(m, "tool_call_id", "") or ""))
        return lc

    def _extract_tool_calls(self,
                            ai_msg: AIMessage,
                            ) -> List[Dict[str, Any]]:
        calls: List[Dict[str, Any]] = []
        tool_calls = getattr(ai_msg, "tool_calls", None)
        if not tool_calls and hasattr(ai_msg, "additional_kwargs"):
            tool_calls = ai_msg.additional_kwargs.get("tool_calls")
        if tool_calls:
            for tc in tool_calls:
                calls.append(
                    {
                        "id": tc.get("id") or f"call_{uuid.uuid4().hex[:12]}",
                        "type": "function",
                        "function": {
                            "name": tc.get("name"),
                            "arguments": json.dumps(tc.get("args") or {}, ensure_ascii=False),
                        },
                    }
                )
        return calls

    async def run(self,
                  messages: List[Any],
                  tools: Optional[List[Any]] = None,
                  tool_choice: Optional[Any] = None,
                  ) -> Dict[str, Any]:
        lc_msgs = self._oai_to_lc_messages(messages)
        lc_tools = self._build_tools(tools)
        graph = self._build_graph(lc_tools)

        state = await graph.ainvoke({"messages": lc_msgs},
                                    config={"recursion_limit": 3},
                                    )
        msgs = state.get("messages", [])

        last_ai: Optional[AIMessage] = None
        for msg in reversed(msgs):
            if isinstance(msg, AIMessage):
                last_ai = msg
                break
        if not last_ai:
            return {"content": "", "finish_reason": "stop", "usage": {}}
        calls = self._extract_tool_calls(last_ai)
        if calls:
            return {"tool_calls": calls, "finish_reason": "tool_calls", "usage": {}}
        return {"content": last_ai.content or "", "finish_reason": "stop", "usage": {}}

    async def run_stream(self,
                         messages: List[Any],
                         tools: Optional[List[Any]] = None,
                         tool_choice: Optional[Any] = None,
                         timeout_s: Optional[int] = None,
                         ) -> AsyncGenerator[Dict[str, Any], None]:
        lc_msgs = self._oai_to_lc_messages(messages)
        lc_tools = self._build_tools(tools)
        graph = self._build_graph(lc_tools)

        async for state in graph.astream({"messages": lc_msgs},
                                         config={"recursion_limit": 3},
                                         ):
            msgs = state.get("messages", [])
            if not msgs:
                continue
            last = msgs[-1]
            if isinstance(last, AIMessage):
                calls = self._extract_tool_calls(last)
                if calls:
                    yield {"tool_calls": calls}
                    yield {"finish_reason": "tool_calls"}
                    return
                text = last.content or ""
                for token in _chunk_text(text):
                    yield {"delta_content": token}
        yield {"finish_reason": "stop"}


def _chunk_text(text: str):
    words = text.split()
    buf: List[str] = []
    for w in words:
        buf.append(w)
        if len(" ".join(buf)) > 24:
            yield " ".join(buf) + " "
            buf = []
    if buf:
        yield " ".join(buf) + " "
