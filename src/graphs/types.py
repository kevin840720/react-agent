# -*- encoding: utf-8 -*-
from __future__ import annotations

from typing import List, Tuple, Any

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
