# -*- encoding: utf-8 -*-
"""
@File    :  simple_langgraph.py
@Time    :  2025/09/09 07:27:38
@Author  :  Kevin Wang
@Desc    :  以 LangGraph 的 Node / Edge / State 邏輯，還原 SimpleEngine 的單步工具呼叫流程。
\n+【注意】測試/範例檔，不參與註冊；請勿加入 ENGINE_REGISTRY 或在 app 路由中引用。
"""

from __future__ import annotations

import json
import uuid
from typing import (Any,
                    AsyncGenerator,
                    Dict,
                    Hashable,
                    List,
                    Tuple,
                    )
from typing_extensions import (Annotated,
                               TypedDict,
                               )

from langgraph.graph import (END,
                             START,
                             StateGraph,
                             )
from langgraph.graph.state import CompiledStateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from langchain_core.tools.base import BaseTool
from langchain_core.messages import (AIMessage,
                                     BaseMessage,
                                     )
from langchain_openai import ChatOpenAI

from adapters.mcp import MCPAdapter
from graphs.types import ChatPayload
from tools.weather import get_weather


class GraphState(TypedDict):  # TypedDict 會進行 key 檢查，確定 key 必須有 messages。此處的 messages 不是 attributes
    # 寫法參考：https://langchain-ai.github.io/langgraph/concepts/low_level#serialization
    # 注意：此處為小型 Graph，為避免過度設計，未區分 InputState / OverallState / PrivateState / OutputState；僅以單一 GraphState 承載所有需要的通道（keys）。
    # 若未來圖變大（節點/分支增多），建議導入分層：
    #     - InputState/OutputState：作為對外穩定 I/O 契約
    #     - OverallState：內部全集狀態（所有通道的集合）
    #     - PrivateState：僅供內部節點溝通的私有通道
    messages:Annotated[List[BaseMessage],add_messages]  # add_messages 會有實際作用，他不只是 Annotation (官方文件中被稱作 reducer function)

class GraphStateUpdate(TypedDict, total=False):
    # - 僅用於型別標註（annotation），語義上是 GraphState 的子集（Partial）。
    # - 為何獨立一個 class：
    #   1) total=False 明確表達「節點只回傳要更新的鍵」，不是整包 State
    #   2) 語義上為 GraphState 的子集（Partial），但 Python 型別系統沒有通用的 Partial[TypedDict] 推導；因此需「重寫對應欄位的型別註記」。
    #   3) 明確拒絕 Dict[str,Any] 這種寬鬆型別，保留 reducer 註記與合併語義。

    # total=False：所有鍵改為「可選」，節點只需回傳要更新的鍵（Partial 更新）。
    messages:Annotated[List[BaseMessage],add_messages]

class LangGraphSimpleEngine:
    """用 LangGraph Node / Edge / State 還原 SimpleEngine 的單步工具呼叫邏輯。

    設計重點（Node / Edge / State）：
    - State（對話狀態）
        - 以 LangGraph 的訊息聚合器 add_messages 管理欄位 messages。
        - 輸入採用既有的 ChatPayload 轉換（payload.to_langchain_history），避免重複轉換邏輯。
        - Docs: https://langchain-ai.github.io/langgraph/concepts/low_level/#state
    - Nodes（節點）
        - model：將 llm 綁定 tools 後進行一次 invoke，產生 AIMessage，可能包含 tool_calls。
        - tools：使用 LangGraph 的 ToolNode 執行工具，將工具輸出回寫至訊息串。
    - Edges（邊/流向）
        - model → should_continue → tools 或 END：若最後訊息含 tool_calls，轉到 tools，否則結束。
        - tools → model：工具執行後回到 model，直到不再需要工具為止。

    事件輸出（與 SimpleEngine 對齊）：
    - 模型串流 → 產生 {type:"delta", text}
    - 工具開始 → 產生 {type:"tool_start", id, name, arguments_json}
    - 圖終止 → 產生 {type:"finish"}

    架構原則：
    - 不做相容性層與多餘抽象，最小可用；工具清單仍由 MCP 合併注入。
    - 不改變外部使用者介面與資料模型；保持 SimpleEngine 的方法簽章與事件格式。
    """

    def __init__(self,
                 model_name:str,
                 temperature:float=0.7,
                 mcp_adapter:MCPAdapter=None,
                 ):
        self.llm = ChatOpenAI(model=model_name,
                              temperature=temperature,
                              streaming=True,
                              )
        self.tools = [get_weather]
        self.mcp_adapter = mcp_adapter

        self._compiled_graph = None

    async def _build_agent(self,)-> CompiledStateGraph:
        """以 LangGraph 組裝簡單工具代理（非 prebuilt），回傳 CompiledStateGraph。

        - 綁定工具於 LLM（llm.bind_tools）；避免額外自定義解析。
        - 使用 StateGraph + ToolNode；條件邊決定是否進入工具節點。
        - 僅保留必要的兩個節點（model / tools），簡潔明瞭。
        """

        tools:List[BaseTool] = list(self.tools)
        if self.mcp_adapter:
            mcp_tools = await self.mcp_adapter.get_langchain_tools()
            if mcp_tools:
                tools.extend(mcp_tools)

        llm_with_tools = self.llm.bind_tools(tools)

        # GraphState / GraphStateUpdate 定義於模組層級，以避免型別註解解析 NameError。

        async def model_node(state:GraphState) -> GraphStateUpdate:
            # 定義 "model" Node 的 action
            # 規範：
            # - 不要就地 mutate state（例如 append/extend）；Node 只回傳「部分更新」。
            # - 回傳的部分更新會在執行期由 LangGraph 依 State 的 reducer 自動合併進整體 State。
            # - 因使用 add_messages，回傳值必須是 List[BaseMessage]（清單），不是單一訊息物件。
            resp = await llm_with_tools.ainvoke(state["messages"])
            return {'messages': [resp]}  # 由於我們定義 add_messages 來聚合以更新 State，所以直接輸出多的部份就好

        def should_continue(state:GraphState) -> Hashable:
            # Edge 決策：若最後訊息包含 tool_calls，轉入 tools；否則結束（END）。
            last = state["messages"][-1]
            if isinstance(last, AIMessage) and last.tool_calls:
                return "tools"
            return END

        tool_node = ToolNode(tools)

        graph = StateGraph(GraphState)
        # 拓樸：            ┌────────┐    
        #      START ─────>│ model  ├─── tool_calls ? ──no──> END
        #                  └───┬────┘         │
        #                      Ʌ             yes
        #                      │              │ 
        #                      │              V 
        #                      │        ┌───────────┐
        #                      └────────┤   tools   │
        #                               └───────────┘
        graph.add_node("model", model_node)
        graph.add_node("tools", tool_node)
        graph.add_edge(START, "model")
        graph.add_conditional_edges("model", should_continue, {"tools": "tools", END: END})
        graph.add_edge("tools", "model")
        compiled:CompiledStateGraph = graph.compile()
        return compiled

    async def get_agent(self,)-> CompiledStateGraph:
        if not self._compiled_graph:
            self._compiled_graph = await self._build_agent()
        return self._compiled_graph
        
    async def arun_with_events(self,
                               payload:ChatPayload,
                               ) -> Tuple[str,List[Dict[str,Any]]]:
        # 非串流一次執行：收集工具開始事件，最終輸出取自圖的終態（on_graph_end）。
        agent = await self.get_agent()
        tool_events:List[Dict[str,Any]] = []
        final_text:str = ""

        input_obj = {"messages": payload.to_langchain_history()}

        # astream_events(version="v2")：LangGraph 的事件流統一入口。
        async for ev in agent.astream_events(input_obj, version="v2"):
            event_name = ev["event"]
            if event_name == "on_tool_start":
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
            elif event_name == "on_chain_end":
                data = ev.get("data", {})
                output = data.get("output") if isinstance(data, dict) else None
                if isinstance(output, dict):
                    messages = output.get("messages")
                    if isinstance(messages, list) and messages:
                        last = messages[-1]
                        # BaseMessage or serialized dict
                        if isinstance(last, BaseMessage):
                            content = last.content
                        elif isinstance(last, dict):
                            content = last.get("content", "")
                        else:
                            content = ""
                        if isinstance(content, str):
                            final_text = content
                        elif isinstance(content, list):
                            parts = []
                            for p in content:
                                if isinstance(p, dict) and "text" in p:
                                    parts.append(p["text"])
                            final_text = "".join(parts)
                        else:
                            final_text = ""
        return final_text, tool_events

    async def astream_events(self,
                             payload:ChatPayload,
                             ) -> AsyncGenerator[Dict[str,Any],None]:
        # 串流事件：直接映射 LangGraph 事件為 delta/tool_start/finish。
        agent = await self.get_agent()
        input_obj = {"messages": payload.to_langchain_history()}
        async for ev in agent.astream_events(input_obj, version="v2"):
            event_name = ev["event"]
            if event_name in ("on_chat_model_stream", "on_model_stream"):
                data = ev["data"]
                chunk = data["chunk"]
                text = chunk.content
                if isinstance(text, str) and text:
                    yield {"type": "delta", "text": text}
                elif isinstance(text, list) and text:
                    parts = []
                    for p in text:
                        if isinstance(p, dict) and "text" in p:
                            parts.append(p["text"])
                    if parts:
                        yield {"type": "delta", "text": "".join(parts)}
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
