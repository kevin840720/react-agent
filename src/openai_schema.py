# -*- encoding: utf-8 -*-
"""
@File    :  openai_schema.py
@Time    :  2025/09/02 06:22:10
@Author  :  Kevin Wang
@Desc    :  None
"""

from __future__ import annotations

import uuid
from typing import Any, Dict, List, Literal, Optional
import time

from pydantic import BaseModel, Field, field_validator


Role = Literal["system", "user", "assistant", "tool"]

class StreamOptions(BaseModel):
    """OpenAI `stream_options` 相容模型（最小子集）。

    參考：https://platform.openai.com/docs/api-reference/chat/streaming
    當 `include_usage=True` 時，最後一個 chunk 可攜帶 `usage`，且 `choices` 可能為空。
    """
    include_usage: bool = False


# ==================================== Chat Completion Request =====================================
class ToolFunction(BaseModel):
    """OpenAI 工具函數定義（function schema）。

    對齊 Chat Completions 的 `tools[].function` 結構，用於宣告工具名稱、說明與
    JSON Schema 參數。

    參考：
    - Chat Completions（tools）：https://platform.openai.com/docs/api-reference/chat/create
    - Tool calling/Function calling 指南：https://platform.openai.com/docs/guides/function-calling
    """
    name:str
    description:Optional[str]=None
    parameters:Optional[Dict[str,Any]]=None


class ToolSpec(BaseModel):
    """OpenAI 工具規格外層容器。

    目前僅支援 `type: "function"`，其內容由 `ToolFunction` 描述。

    參考：
    - Chat Completions（tools）：https://platform.openai.com/docs/api-reference/chat/create
    """
    type:Literal["function"]="function"
    function:ToolFunction


class ToolCallFunction(BaseModel):
    """OpenAI 串流或最終回覆中的工具呼叫函數資訊。

    用於 `message.tool_calls[*].function` 或串流 `delta.tool_calls[*].function`。

    參考：
    - Chat Completions（工具呼叫結果）：https://platform.openai.com/docs/api-reference/chat/object#chat/object-message_tool_calls
    """
    name:str
    arguments:str


class ToolCall(BaseModel):
    """OpenAI 工具呼叫項目（非串流）。

    對應 `choices[*].message.tool_calls[*]`，`arguments` 需為 JSON 字串。

    參考：
    - Chat Completions 回覆物件（message.tool_calls）：https://platform.openai.com/docs/api-reference/chat/object#chat/object-message_tool_calls
    """
    id:str=Field(default_factory=lambda:f"call_{uuid.uuid4().hex[:12]}")
    type:Literal["function"]="function"
    function:ToolCallFunction


class ChatMessage(BaseModel):
    """OpenAI Chat 訊息（請求/歷史訊息）。

    用於 `ChatCompletionRequest.messages`。支援 `role`（system/user/assistant/tool）、
    `tool_calls` 以及工具回條 `tool_call_id`。

    參考：
    - ChatCompletions 請求：https://platform.openai.com/docs/api-reference/chat/create
    - 訊息物件定義：
      https://platform.openai.com/docs/api-reference/chat/create#chat-create-messages
    """
    role:Role
    content:Optional[str]=None
    name:Optional[str]=None
    tool_call_id:Optional[str]=None
    tool_calls:Optional[List[ToolCall]]=None

    @field_validator("tool_calls", mode="before")
    def empty_list_none(cls, v):  # noqa: N805
        return v or None


class ChatCompletionRequest(BaseModel):
    """OpenAI Chat Completions 請求物件（相容格式）。

    主要欄位：`model`、`messages`、（選用）`tools`、`tool_choice`、`stream`。

    參考：https://platform.openai.com/docs/api-reference/chat/object
    """
    model:str
    messages:List[ChatMessage]
    stream:bool=False
    user:Optional[str]=None
    session_id:Optional[str]=None
    tools:Optional[List[ToolSpec]]=None
    tool_choice:Optional[Literal["auto","none"]]="auto"
    # 與 OpenAI 相容的串流選項（目前僅支援 include_usage）
    stream_options: Optional[StreamOptions] = None

# ==================================================================================================

# ==================================== Chat Completion Response ====================================
class ChoiceMessage(BaseModel):
    """回應中的訊息。

    內容包含 `content` 或 `tool_calls`。對齊 OpenAI `choices[*].message` 結構。

    參考：https://platform.openai.com/docs/api-reference/chat/object#chat/object-choices
    """
    role:Literal["assistant"]
    content:Optional[str]=None
    tool_calls:Optional[List[ToolCall]]=None


class Choice(BaseModel):
    """其中一筆回應

    屬性:
        index (int): 
            此選項在 `choices` 陣列中的索引（從 0 開始）。

        finish_reason (Optional[str]): 
            模型停止生成的原因。可能值包括:
              - "stop": 正常結束。
              - "length": 達到最大 token 數。
              - "tool_calls": 模型呼叫了工具。
              - "content_filter": 內容被過濾。
              - None: 尚未指定或未知。

        message (ChoiceMessage): 
            模型產生的訊息物件。

    參考:
        https://platform.openai.com/docs/api-reference/chat/object#chat/object-choices
    """
    index:int
    finish_reason:Optional[str]=None
    message:ChoiceMessage


class Usage(BaseModel):
    """Token 使用統計（簡化版）。

    對齊 OpenAI 的 usage 欄位名稱，但本實作提供最小子集。

    參考：https://platform.openai.com/docs/api-reference/chat/object#chat/object-usage
    """
    prompt_tokens:int=0
    completion_tokens:int=0
    total_tokens:int=0


class ChatCompletionResponse(BaseModel):
    """OpenAI Chat Completions 回應物件（相容格式）。

    說明：此模型對齊 OpenAI "Chat Completions" API 的回傳結構，
    為最小可用子集（minimal subset），並非自訂格式。前端（如 OpenWebUI）
    可直接依此解析回覆、工具呼叫與終止原因。

    主要欄位（與 OpenAI 規範對齊）：
    - `id`: 回應唯一識別（例：`chatcmpl_*`）。
    - `object`: 固定為 `"chat.completion"`。
    - `created`: Unix 時間戳。
    - `model`: 產生此回應的模型 ID。
    - `choices`: 裡面包含模型可能產生的多個回覆 (Choice)。
        - 預設情況 (n=1)，只有一個回覆。
        - 如果 n > 1，則會有多個回覆，每個回覆在陣列中有自己的 index。
        - 每個回覆 (Choice) 主要包含:
            index         -> 這個回覆在陣列中的位置 (從 0 開始)
            message       -> 真正的回覆內容 (角色、文字、工具呼叫等)
            finish_reason -> 為什麼這個回覆結束 (例如 "stop" 表示正常結束)
    - `usage`: 統計用 token 計數（本實作提供簡化欄位）。

    註：若需更完整相容（如 `logprobs`、`system_fingerprint` 等），
    可在此模型擴充對應欄位。

    參考：https://platform.openai.com/docs/api-reference/chat/object
    """
    id:str=Field(default_factory=lambda: f"chatcmpl_{uuid.uuid4().hex[:24]}")  # 文件中並未限制要以 chatcmpl_* 開頭
    object:Literal["chat.completion"]="chat.completion"
    created:int=Field(default_factory=lambda: int(time.time()))
    model:str
    choices:List[Choice]
    usage:Usage=Field(default_factory=Usage)

    @classmethod
    def from_engine_result(cls, request: ChatCompletionRequest, result: Dict[str, Any]):
        msg = ChoiceMessage(role="assistant", content=result.get("content"))
        if result.get("tool_calls"):
            msg.tool_calls = [ToolCall(**tc) for tc in result["tool_calls"]]
        choice = Choice(index=0, finish_reason=result.get("finish_reason"), message=msg)
        usage = Usage(**result.get("usage", {}))
        return cls(model=request.model, choices=[choice], usage=usage)

# ==================================================================================================

class DeltaToolCallFunction(BaseModel):
    """串流回覆中工具呼叫函數資訊的增量片段（delta）。

    可能於多個 chunk 中逐步補齊 `name` 與 `arguments`。

    參考：
    - Chat Completions 串流（tool_calls delta）：
      https://platform.openai.com/docs/api-reference/chat/streaming
    """
    name: Optional[str] = None
    arguments: Optional[str] = None


class DeltaToolCall(BaseModel):
    """串流回覆中單一工具呼叫的增量（delta）。

    使用 `index` 對應 `tool_calls` 陣列位置，`id` 可能於後續 chunk 才補上。

    參考：
    - Chat Completions 串流（delta 結構）：
      https://platform.openai.com/docs/api-reference/chat/streaming
    """
    index: int
    id: Optional[str] = None
    type: Literal["function"] = "function"
    function: Optional[DeltaToolCallFunction] = None


class ChoiceDelta(BaseModel):
    """串流回覆中的增量訊息（assistant 角色）。

    可能只包含新增的 `content` 或 `tool_calls` 的部分欄位。

    參考：
    - Chat Completions 串流（choices[].delta）：
      https://platform.openai.com/docs/api-reference/chat/streaming
    """
    role: Optional[Literal["assistant"]] = None
    content: Optional[str] = None
    tool_calls: Optional[List[DeltaToolCall]] = None


class ChoiceChunk(BaseModel):
    """串流回覆中的單一 choice chunk。

    包含 `delta` 以及可選的 `finish_reason`。

    參考：
    - Chat Completions 串流（chunk 結構）：
      https://platform.openai.com/docs/api-reference/chat/streaming
    """
    index: int
    delta: ChoiceDelta
    finish_reason: Optional[str] = None


class ChatCompletionChunk(BaseModel):
    """OpenAI Chat Completions 串流回覆物件（chunk）。

    `object` 固定 `"chat.completion.chunk"`，每次 SSE 傳送一個 chunk。

    參考：https://platform.openai.com/docs/api-reference/chat_streaming/streaming
    """
    id:str = Field(default_factory=lambda: f"chatcmpl_{uuid.uuid4().hex[:24]}")
    object:Literal["chat.completion.chunk"] = "chat.completion.chunk"
    created:int = Field(default_factory=lambda: int(time.time()))
    model:str
    choices:List[ChoiceChunk]
    usage:Optional[Usage]=None  # 要透過設定 stream_options: {"include_usage": true}

    @classmethod
    def from_engine_chunk(cls, request: ChatCompletionRequest, chunk: Dict[str, Any]):
        """依引擎輸出片段組裝成 OpenAI 串流 chunk。

        此方法將內部推理引擎輸出的片段（delta 內容、工具呼叫、
        結束原因或 usage 統計）轉換為與 OpenAI Chat Completions
        串流相容的 `ChatCompletionChunk` 物件。

        Args:
            request (ChatCompletionRequest): 當前請求物件，主要用於帶出 `model` 值。
            chunk (Dict[str, Any]): 引擎回傳的片段資料，支援下列鍵：
                - `delta_content` (str): 累積的 assistant 文字增量。
                - `tool_calls` (List[Dict]): 工具呼叫的增量資訊（可逐次補齊 name/arguments/id）。
                - `finish_reason` (str): 本次生成結束原因（如 "stop"、"length"、"tool_calls"）。
                - `usage` (Dict): Token 統計資訊。

        Returns:
            ChatCompletionChunk: 與 OpenAI 規格相容的串流回覆 chunk。

        Note:
            - 當 `chunk` 不含上述已知鍵時，回傳空的 `delta` 以維持串流協議。
        """
        # chunk can be {"delta_content": "..."} or {"tool_calls": [...]}
        if "delta_content" in chunk:
            choice = ChoiceChunk(index=0,
                                 delta=ChoiceDelta(role="assistant", content=chunk["delta_content"]),
                                 )
            return cls(model=request.model, choices=[choice])
        elif "tool_calls" in chunk:
            delta_calls: List[DeltaToolCall] = []
            for i, tc in enumerate(chunk["tool_calls"]):
                delta_calls.append(
                    DeltaToolCall(
                        index=i,
                        id=tc.get("id"),
                        function=DeltaToolCallFunction(
                            name=tc.get("function", {}).get("name"),
                            arguments=tc.get("function", {}).get("arguments"),
                        ),
                    )
                )
            choice = ChoiceChunk(index=0, delta=ChoiceDelta(role="assistant", tool_calls=delta_calls))
            return cls(model=request.model, choices=[choice])
        elif "finish_reason" in chunk:
            choice = ChoiceChunk(index=0, delta=ChoiceDelta(), finish_reason=chunk["finish_reason"])
            return cls(model=request.model, choices=[choice])
        elif "usage" in chunk:
            return cls(model=request.model, choices=[], usage=Usage(**(chunk.get("usage") or {})))
        else:
            # Fallback to empty delta
            choice = ChoiceChunk(index=0, delta=ChoiceDelta())
            return cls(model=request.model, choices=[choice])

# ==================================================================================================
class ModelCard(BaseModel):
    """模型列表回應項目（對齊 OpenAI Models API）。

    用於 `GET /v1/models` 的回應 `data[*]`。僅使用最小欄位集合。

    參考：
    - Models API：
      https://platform.openai.com/docs/api-reference/models/list
    """
    id: str
    object: Literal["model"] = "model"
    owned_by: Literal["Kevin.Wang"] = "Kevin.Wang"

