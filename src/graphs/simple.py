
from __future__ import annotations

import asyncio
import json
import uuid
from typing import Any, AsyncGenerator, Dict, Hashable, List, Tuple
from typing_extensions import Annotated, TypedDict

from langchain.agents import AgentType, initialize_agent
from langchain.agents.agent import AgentExecutor
from langchain_core.tools.base import BaseTool
from langchain_core.messages import BaseMessage
from langchain_openai import ChatOpenAI
from langchain.callbacks.base import AsyncCallbackHandler

from langgraph.graph import StateGraph, START, END
from langgraph.graph.state import CompiledStateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langchain_core.messages import AIMessage

from adapters.mcp import MCPAdapter
from graphs.types import ChatPayload
from tools.weather import get_weather


class StreamCollector(AsyncCallbackHandler):
    """
    收集並轉發 LangChain 事件到 asyncio.Queue 的回呼處理器。

    提供以下事件攔截：
    - on_agent_action: 代理執行動作時觸發 (langchain.agents.agent.AgentAction)
    - on_agent_finish: 代理完成時觸發 (langchain.agents.agent.AgentFinish)
    - on_chain_start: Chain 開始執行時觸發 (langchain.chains.base.Chain)
    - on_chain_end: Chain 結束執行時觸發 (Chain 回傳 outputs: Dict[str, Any])
    - on_chain_error: Chain 執行錯誤時觸發
    - on_chat_model_start: Chat 模型開始時觸發 (langchain_core.language_models.chat_models.BaseChatModel)
    - on_llm_start: LLM 開始執行時觸發 (langchain_core.language_models.llms.BaseLLM)
    - on_llm_new_token: LLM 輸出新 token 時觸發
    - on_llm_end: LLM 結束執行時觸發 (langchain_core.outputs.LLMResult)
    - on_llm_error: LLM 執行錯誤時觸發
    - on_tool_start: 工具呼叫開始時觸發 (langchain.tools.base.BaseTool)
    - on_tool_end: 工具呼叫結束時觸發
    - on_tool_error: 工具呼叫錯誤時觸發
    - on_retriever_start: 檢索開始時觸發 (langchain.schema.retriever.BaseRetriever)
    - on_retriever_end: 檢索結束時觸發 (List[langchain_core.documents.Document])
    - on_retriever_error: 檢索錯誤時觸發
    - on_retry: 重試事件觸發
    - on_text: 一般文字事件觸發(就只是單純的手動 Log，你可以紀錄 log 到 queue 中)
    - on_custom_event: 自定義事件觸發
    """

    def __init__(self,
                 queue:asyncio.Queue,
                 ):
        """
        初始化回呼處理器，將事件發送到指定的 asyncio.Queue。

        Args:
            queue (asyncio.Queue): 事件要寫入的佇列。
        """
        self.q = queue

    async def on_llm_new_token(self,
                               token:str,
                               **kwargs:Any,
                               ) -> None:
        """
        接收 LLM 逐 token 的輸出並寫入事件佇列。

        Args:
            token (str): LLM 新產生的 token。
            **kwargs: 其他回呼上下文參數。
        """
        await self.q.put({"type": "delta",
                          "text": token,
                          })

    async def on_chain_end(self,
                           outputs:Dict[str, Any],
                           **kwargs:Any,
                           ) -> None:
        """
        在 Chain 結束時寫入 finish 事件。

        Args:
            outputs (Dict[str, Any]): Chain 的輸出結果。
            **kwargs: 其他回呼上下文參數。
        """
        await self.q.put({"type": "finish"})

    async def on_tool_start(self,
                            serialized:Dict[str,Any],
                            input_str:str,
                            **kwargs:Any,
                            ) -> None:
        """
        工具呼叫開始時觸發：嘗試解析參數並送出工具事件。

        行為:
        - 嘗試以 JSON 解析 `input_str`；成功則原樣作為參數字串。
        - 若解析失敗，則以 {"input": 原字串} 包裝後再序列化為 JSON。

        Args:
            serialized (Dict[str, Any]): LangChain 序列化後的工具描述。**沒有固定架構**，以下是其中一種可能
                {
                    "id": ["langchain", "tools", "base", "Tool"],
                    "lc": 1,
                    "type": "constructor",
                    "kwargs": {
                        "name": "get_weather",
                        "description": "Get weather by city",
                        "args_schema": {"title": "GetWeatherInput", "type": "object"}
                        },
                    "name": "get_weather"
                }
            input_str (str): 工具呼叫的原始參數字串。
            **kwargs: 其他回呼上下文參數。
        """
        # Best-effort parse arguments as JSON
        try:
            _ = json.loads(input_str)  # 檢查是否為有效 json
            args_json = input_str
        except Exception:
            args_json = json.dumps({"input": input_str})
        await self.q.put(
            {
                "type": "tool_start",
                "id": f"call_{uuid.uuid4().hex[:12]}",
                "name": serialized.get("name") or serialized.get("name_tool") or "tool",
                "arguments_json": args_json,
            }
        )


class SimpleEngine:
    """A one-shot agent using OpenAI Functions with a small toolset.

    - Executes tools server-side
    - Supports token streaming via callbacks
    """

    def __init__(self,
                 model_name:str,
                 temperature:float=0.7,
                 mcp_adapter:MCPAdapter=None,
                 ):
        """
        建立一個使用 OpenAI Functions 的簡易代理引擎。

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

    async def _build_agent(self,) -> AgentExecutor:
        """
        建立代理執行個體，合併內建工具與 MCP 提供的工具。

        Returns:
            AgentExecutor: LangChain 代理執行個體。
        """
        tools: List[Any] = list(self.tools)
        if self.mcp_adapter:
            try:
                mcp_tools = await self.mcp_adapter.get_langchain_tools()
                if mcp_tools:
                    tools.extend(mcp_tools)
            except Exception:
                # 若 MCP 工具取得失敗，降級只使用內建工具
                pass
        agent = initialize_agent(tools=tools,
                                 llm=self.llm,
                                 agent=AgentType.OPENAI_FUNCTIONS,
                                 verbose=False,
                                 handle_parsing_errors=True,
                                 )
        return agent

    async def arun_with_events(self,
                               payload:ChatPayload,
                               ) -> Tuple[str,List[Dict[str,Any]]]:
        """
        執行一次代理並收集過程中的工具事件。

        此方法同時啟動代理與事件排水協程，最終回傳文字輸出與工具事件列表。

        Args:
            input_text (str): 使用者輸入文字。

        Returns:
            Tuple[str, List[Dict[str, Any]]]: (最終輸出文字, 工具事件列表)。
        """
        queue:asyncio.Queue = asyncio.Queue()  # 自動避免 race condition 的 Queue
        cb = StreamCollector(queue)
        tool_events:List[Dict[str,Any]] = []

        async def drain() -> None:
            # Drain events but keep for return
            while True:
                ev = await queue.get()
                if ev["type"] == "tool_start":
                    tool_events.append(ev)
                if ev["type"] == "finish":
                    break

        # Fire both agent run and drain concurrently (use ainvoke with chat history)
        agent = await self._build_agent()
        history = payload.to_langchain_history()
        run_task = asyncio.create_task(
            agent.ainvoke({"input": history},
                          config={"callbacks": [cb]},
                          )
        )
        drain_task = asyncio.create_task(drain())

        result = await run_task
        final_text = result["output"]
        await drain_task
        return final_text, tool_events

    async def astream_events(self,
                             payload:ChatPayload,
                             ) -> AsyncGenerator[Dict[str,Any],None]:
        """
        以串流方式產生事件（delta / tool_start / finish）。

        建立事件佇列並透過回呼逐步寫入，呼叫端可逐項取得事件。

        Args:
            input_text (str): 使用者輸入文字。

        Yields:
            Dict[str, Any]: 事件物件，例如 {"type": "delta" | "tool_start" | "finish", ...}。
        """
        queue: asyncio.Queue = asyncio.Queue()
        cb = StreamCollector(queue)

        async def produce():
            agent = await self._build_agent()
            history = payload.to_langchain_history()
            await agent.ainvoke({"input": history},
                                config={"callbacks": [cb]},
                                )

        producer = asyncio.create_task(produce())  # asyncio.create_task 會將 Coroutine 交給 event loop，立即排程執行
        try:
            while True:
                ev = await queue.get()
                yield ev
                if ev["type"] == "finish":
                    break
        finally:
            await asyncio.wait([producer], timeout=0)  # asyncio.wait 你要等待協程的策略以時間
