from __future__ import annotations

import json
import uuid
from typing import Any, AsyncGenerator, Dict, List, Tuple

from langchain_openai import ChatOpenAI
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import create_react_agent

from adapters.mcp import MCPAdapter
from tools.weather import get_weather
from graphs.types import ChatPayload


class ReActEngine:
    """使用 LangGraph 實作的簡易代理引擎，設定與 SimpleEngine 相同。

    - 使用 LangGraph prebuilt ReAct agent
    - 保留工具事件與最終輸出
    """

    def __init__(self,
                 model_name:str,
                 temperature:float=0.7,
                 mcp_adapter:MCPAdapter=None,
                 ):
        """
        建立一個使用 LangGraph ReAct 的簡易代理引擎。

        Args:
            model_name (str): 使用的聊天模型名稱。
            temperature (float, optional): 取樣溫度，預設 0.7。
        """
        self.llm = ChatOpenAI(model=model_name,
                              temperature=temperature,
                              streaming=True,
                              )
        self.tools = [get_weather]
        self.mcp_adapter = mcp_adapter

    async def _build_agent(self,) -> CompiledStateGraph:
        tools: List[Any] = list(self.tools)
        if self.mcp_adapter:
            mcp_tools = await self.mcp_adapter.get_langchain_tools()
            if mcp_tools:
                tools.extend(mcp_tools)
        agent = create_react_agent(self.llm, tools)
        return agent

    async def arun_with_events(self,
                               payload:ChatPayload,
                               ) -> Tuple[str,List[Dict[str,Any]]]:
        """
        執行一次代理並收集過程中的工具事件（透過 LangGraph 事件流）。

        Returns:
            (最終輸出文字, 工具事件列表)
        """
        agent = await self._build_agent()
        tool_events:List[Dict[str,Any]] = []
        chunks:List[str] = []

        input_obj = {"messages": payload.to_tuples()}

        async for ev in agent.astream_events(input_obj, version="v2"):
            event_name = ev["event"]
            if event_name in ("on_chat_model_stream", "on_model_stream"):
                data = ev["data"]
                chunk = data["chunk"]
                text = chunk.content
                if text:
                    chunks.append(text)
            elif event_name == "on_tool_start":
                name = ev["name"]
                data = ev["data"]
                input_payload = data["input"]
                args_json = input_payload if isinstance(input_payload, str) else json.dumps(input_payload)
                tool_events.append({
                    "type": "tool_start",
                    "id": f"call_{uuid.uuid4().hex[:12]}",
                    "name": name,
                    "arguments_json": args_json,
                })

        final_text = "".join(chunks)
        return final_text, tool_events

    async def astream_events(self,
                             payload:ChatPayload,
                             ) -> AsyncGenerator[Dict[str,Any],None]:
        """
        以 LangGraph 事件流方式產生事件（delta / tool_start / finish）。
        """
        agent = await self._build_agent()
        input_obj = {"messages": payload.to_tuples()}
        async for ev in agent.astream_events(input_obj, version="v2"):
            event_name = ev["event"]
            if event_name in ("on_chat_model_stream", "on_model_stream"):
                data = ev["data"]
                chunk = data["chunk"]
                text = chunk.content
                if text:
                    yield {"type": "delta", "text": text}
            elif event_name == "on_tool_start":
                name = ev["name"]
                data = ev["data"]
                input_payload = data["input"]
                args_json = input_payload if isinstance(input_payload, str) else json.dumps(input_payload)
                yield {
                    "type": "tool_start",
                    "id": f"call_{uuid.uuid4().hex[:12]}",
                    "name": name,
                    "arguments_json": args_json,
                }
        yield {"type": "finish"}
