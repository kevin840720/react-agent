# -*- encoding: utf-8 -*-
"""
@File    :  sse.py
@Time    :  2025/09/01 19:06:24
@Author  :  Kevin Wang
@Desc    :  None
"""


def format_sse(data_str: str) -> bytes:
    """格式化單一 Server‑Sent Events (SSE) 的 data 框架。

    此工具函式會將已序列化的有效負載（例如 OpenAI ChatCompletionChunk
    的 JSON 字串）包裝為符合 SSE 規範的事件框架 "data: <payload>\n\n"，
    並以 UTF‑8 編碼為位元組後回傳。

    為什麼需要：
    - SSE 的線路格式有嚴格要求（每行以 `data:` 前綴，事件以空白行分隔）。
      將格式化集中在此可避免遺漏結尾空白行等細節造成的串流問題。
    - FastAPI 的 `StreamingResponse` 需要一個輸出位元組的迭代器；
      本函式可統一處理每個區塊的分幀與編碼，確保一致性。

    Args:
      data_str: 要作為事件資料傳送的字串。通常是 JSON 字串，或串流結尾用的
        "[DONE]" 標記。

    Returns:
      bytes: 以 UTF‑8 編碼的單一 SSE 框架（b"data: <payload>\n\n"）。

    Example:
      >>> format_sse('{"object":"chat.completion.chunk"}')
      b'data: {"object":"chat.completion.chunk"}\n\n'
    """
    return (f"data: {data_str}\n\n").encode("utf-8")
