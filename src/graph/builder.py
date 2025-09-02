from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from typing import Any, AsyncGenerator, Dict, List, Optional

from langgraph.prebuilt import create_react_agent
from langchain_openai import ChatOpenAI
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage, BaseMessage
from langchain_core.tools import Tool


@dataclass
class BuildOptions:
    model: str


class ReActEngine:
    """以 LangGraph 建立的 ReAct 推理引擎（中斷於工具前，僅輸出 tool_calls）。

    概念與目的
    - 主要功能：
      1) 將 OpenAI 相容的 `messages` 轉換為 LangChain 訊息，
      2) 以 `create_react_agent` 建立 ReAct agent，
      3) 設定 `interrupt_before=["tools"]`，在工具執行前中斷，
      4) 輸出 OpenAI 相容的 `tool_calls` 或最終文字回覆。
    - 目的：讓後端只負責思考與規劃，工具真正的 I/O 交由前端（MCP/mcpo）執行，
      後端不直接觸碰外部資源，簡化安全與責任邊界。

    行為特性
    - 回合上限：以 `recursion_limit=3` 限制每次推理最多 3 次工具互動回合。
    - 串流：`run_stream` 會逐步輸出文字增量；若產生 `tool_calls`，則以
      `finish_reason="tool_calls"` 收斂，交由前端執行工具。
    - 工具：後端僅將前端提供的工具規格包成 LangChain `Tool`（以 no-op 實作），
      實際執行會被中斷，不在後端發生。

    Args:
      opts: 引擎建構參數，當前僅使用 `model` 指定底層 LLM（例如 OpenAI 模型 ID）。
    """

    def __init__(self,
                 opts:BuildOptions,
                 ):
        """建立引擎實例。

        Args:
          opts: 建構選項，目前使用 `opts.model` 指定底層 LLM 模型 ID。
        """
        model_aliases = {
            "react-gpt-4o": "gpt-4o",
            "react-gpt-4.1": "gpt-4.1",
        }

        # 取得使用者指定的模型字串並去除前後空白
        requested = (opts.model or "").strip()
        if not requested:  # 未提供模型參數屬於使用錯誤
            raise ValueError("model is required")

        # 先嘗試以固定別名對應出實際模型 ID
        resolved = model_aliases.get(requested)
        # 若無固定別名，且以通用前綴 react- 開頭，則取其後綴作為實際模型 ID
        if resolved is None and requested.startswith("react-"):
            suffix = requested[len("react-"):]
            if not suffix:  # 僅有前綴而無後綴屬於無效別名
                raise ValueError("invalid model alias: 'react-' with empty target")
            resolved = suffix

        # 最終模型：有對應則用對應，否則回退到使用者原字串
        self.model = resolved or requested

    def _build_tools(self,
                     tools:Optional[List[Dict[str,Any]]],
                     ) -> List[Tool]:
        """依前端提供的工具規格建立 no-op LangChain `Tool`。

        工具僅用於讓 agent 規劃與產生 `tool_calls`，後端不執行工具本體；
        若真的被呼叫將 raise 例外，正常流程下不會觸發（因已在工具前中斷）。

        Args:
          tools: OpenAI 相容 `tools` 規格清單（type=function）。

        Returns:
          List[Tool]: 轉換後的 LangChain 工具清單（no-op）。
        """
        if not tools:
            return []
        built:List[Tool] = []
        for spec in tools:
            fn = spec.get("function", {})
            name = fn.get("name", "tool")
            description = fn.get("description", "Frontend-executed tool")

            def _noop_tool(**kwargs):  # backend不執行工具，僅輸出tool_calls
                raise RuntimeError("Tool execution is handled by the frontend (MCP)")

            built.append(Tool(name=name, description=description, func=_noop_tool))
        return built

    def _build_graph(self,
                     tools:List[Tool],
                     ):
        """建立 ReAct agent 並設定在工具前中斷。

        Args:
          tools: LangChain `Tool` 清單。

        Returns:
          Any: 經 `compile(interrupt_before=["tools"])` 後的可執行圖（graph）。
        """
        llm = ChatOpenAI(model=self.model, streaming=True)
        # 無工具時不要指定 interrupt_before，避免 "Interrupt node `tools` not found"
        if not tools:
            agent = create_react_agent(llm, tools)
            return agent
        # 有工具時在工具前中斷
        agent = create_react_agent(llm, tools, interrupt_before=["tools"])  # 在工具前中斷，輸出tool_calls
        return agent

    def _oai_to_lc_messages(self,
                            messages:List[Dict[str, Any]],
                            ) -> List[BaseMessage]:
        """將 OpenAI 相容 messages 轉為 LangChain 訊息。

        Args:
          messages: OpenAI Chat 格式訊息陣列。

        Returns:
          List[BaseMessage]: LangChain 訊息清單（含 System/Human/AI/Tool）。
        """
        lc: List[BaseMessage] = []
        for m in messages:
            role = m.get("role")
            if role == "system":
                lc.append(SystemMessage(content=m.get("content") or ""))
            elif role == "user":
                lc.append(HumanMessage(content=m.get("content") or ""))
            elif role == "assistant":
                ai = AIMessage(content=m.get("content") or "")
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
                lc.append(ToolMessage(content=m.get("content") or "", tool_call_id=m.get("tool_call_id") or ""))
        return lc

    def _extract_tool_calls(self,
                            ai_msg:AIMessage,
                            ) -> List[Dict[str, Any]]:
        """自 AI 訊息中抽取 OpenAI 相容的 tool_calls 結構。

        Args:
            ai_msg: LangChain 的 `AIMessage`，可能攜帶工具呼叫資訊。

        Returns:
            List[Dict[str, Any]]: 符合 OpenAI schema 的 `tool_calls` 清單。

        Note: OpenAI API 進行 tool call 的訊息 Example
            AIMessage(
                content='',
                additional_kwargs={
                    'tool_calls': [
                        {
                            'index': 0,
                            'id': 'call_jxyk2FrOwjCJvCtDS3HngN3o',
                            'function': {
                                'arguments': '{"__arg1":"recent OpenAI news October 2023"}',
                                'name': 'web_search'
                            },
                            'type': 'function'
                        }
                    ]
                },
                response_metadata={
                    'finish_reason': 'tool_calls',
                    'model_name': 'gpt-4o-mini-2024-07-18',
                    'system_fingerprint': 'fp_560af6e559',
                    'service_tier': 'default'
                },
                id='run--e76542a5-f316-4b3c-b3d7-3eb5fdafc731-0',
                tool_calls=[
                    {
                        'name': 'web_search',
                        'args': {'__arg1': 'recent OpenAI news October 2023'},
                        'id': 'call_jxyk2FrOwjCJvCtDS3HngN3o',
                        'type': 'tool_call'
                    }
                ]
            )
        """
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
                  messages: List[Dict[str, Any]],
                  tools: Optional[List[Dict[str, Any]]] = None,
                  tool_choice: Optional[Any] = None,
                  ) -> Dict[str, Any]:
        """執行單次推理，回傳最終 JSON 結果。

        若產生工具呼叫，回傳 `{"tool_calls": [...], "finish_reason": "tool_calls"}`；
        否則回傳最終文字答案 `{"content": "...", "finish_reason": "stop"}`。

        Args:
          messages: OpenAI 相容的訊息序列。
          tools: 可選，OpenAI 相容工具規格（只用於產生 tool_calls）。
          tool_choice: 可選，與 OpenAI 相容之工具選擇策略；目前僅接受並忽略。

        Returns:
          Dict[str, Any]: OpenAI 相容的 ChatCompletion 結果主體（簡化版）。
        """
        lc_msgs = self._oai_to_lc_messages(messages)
        lc_tools = self._build_tools(tools)
        graph = self._build_graph(lc_tools)

        # 直接等待最終（或中斷點）狀態，避免以 astream 逐步掃描
        state = await graph.ainvoke({"messages": lc_msgs},
                                    config={"recursion_limit": 3},
                                    )
        msgs = state.get("messages", [])

        # 處理最後一筆 AIMessage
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
                         messages:List[Dict[str,Any]],
                         tools:Optional[List[Dict[str,Any]]]=None,
                         tool_choice: Optional[Any] = None,
                         timeout_s: Optional[int] = None,
                         ) -> AsyncGenerator[Dict[str,Any],None]:
        """以串流方式逐步輸出內容或 tool_calls。

        產生工具呼叫時，會先輸出 `{"tool_calls": [...]}`，接著輸出
        `{"finish_reason": "tool_calls"}` 並結束；否則以增量方式輸出
        `{"delta_content": "..."}`，最後輸出 `{"finish_reason": "stop"}`。

        Args:
          messages: OpenAI 相容的訊息序列。
          tools: 可選，OpenAI 相容工具規格（只用於產生 tool_calls）。
          tool_choice: 可選，與 OpenAI 相容之工具選擇策略；目前僅接受並忽略。
          timeout_s: 可選，最長串流秒數；目前僅接受並忽略（超時由上層控制）。

        Yields:
          Dict[str, Any]: OpenAI 相容的串流區塊（chunk）。
        """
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


def _chunk_text(text:str):
    """將文字切成小片段，便於 SSE 串流增量輸出。

    Args:
      text: 要分塊的字串。

    Yields:
      str: 較短的文字片段（結尾附帶空白，便於串流顯示）。
    """
    words = text.split()
    buf: List[str] = []
    for w in words:
        buf.append(w)
        if len(" ".join(buf)) > 24:
            yield " ".join(buf) + " "
            buf = []
    if buf:
        yield " ".join(buf) + " "
