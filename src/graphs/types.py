# -*- encoding: utf-8 -*-
from __future__ import annotations

from typing import List, Tuple, Any, Dict, AsyncGenerator, Protocol

from pydantic import BaseModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage


class Message(BaseModel):
    role:str
    content:str


class ChatPayload(BaseModel):
    messages:List[Message]

    def to_tuples(self,) -> List[Tuple[str,str]]:
        return [(m.role, m.content) for m in self.messages]

    def to_langchain_history(self,) -> List[Any]:
        msgs = self.messages
        history:List[Any] = []
        for m in msgs:
            if m.role == "system":
                history.append(SystemMessage(content=m.content))
            elif m.role == "assistant":
                history.append(AIMessage(content=m.content))
            else:
                history.append(HumanMessage(content=m.content))
        return history


class EngineProtocol(Protocol):
    """最小引擎協定：固定方法簽章與事件型別。

    - 僅作為型別約束，不做相容層或執行期檢查。
    - 入參採用共用資料模型 ChatPayload；輸出事件為 Dict[str,Any]。
    - 事件流僅保證 {"type": "delta"|"finish"}，其他鍵依實作附帶。
    """

    async def arun_with_events(self,
                               payload:ChatPayload,
                               ) -> Tuple[str,List[Dict[str,Any]]]:
        ...

    async def astream_events(self,
                             payload:ChatPayload,
                             ) -> AsyncGenerator[Dict[str,Any],None]:
        ...
