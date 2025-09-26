# 事件契約（SSE 與非串流回應）

本文件定義伺服端輸出的「最小事件契約」。目標是維持與 OpenWebUI 相容，並確保穩定、可預期的行為。請勿在未經審核的情況下增加新事件型別或更改語義。

## 串流（/v1/chat/completions，`stream=true`）

- 類型：Server‑Sent Events（SSE），每次送出一個 JSON chunk。
- 事件種類：
  - `delta`：模型增量文字。
    - 格式：`{"type":"delta", "text": "..."}`（內部事件）
    - 對外：轉換為 OpenAI `chat.completion.chunk`，`choices[0].delta.content` 逐步累積。
  - `finish`：生成結束訊號（只會出現一次，且必定為最後）。
    - 格式：`{"type":"finish"}`（內部事件）
    - 對外：轉換為 OpenAI `chat.completion.chunk`，`choices[0].finish_reason = "stop"`。
- 不輸出：`tool_start`/`tool_calls` 等工具事件於串流中不會出現，避免 OpenWebUI 卡在「executing tool...」。
- `usage`：僅當請求含 `stream_options.include_usage=true` 時，於最後一個結束 chunk 之後補送一個帶 `usage` 的空 choices chunk。
- 順序與次數保證：
  - 任意數量的 `delta` → 單一 `finish`（最後一個）。
  - 不保證每個 token 都會個別送出，僅保證序列順序與內容拼接後等價於非串流最終輸出。

## 非串流（/v1/chat/completions，`stream=false`）

- 回傳物件：OpenAI `chat.completion` 相容格式。
- `message.content`：最終完整文字輸出。
- `message.tool_calls`：如有工具呼叫，可能以聚合資訊回傳（最佳努力，非強制）。
- `usage`：最小子集（`prompt_tokens`、`completion_tokens`、`total_tokens`），如無準確統計則以 0 佔位。

## 穩定性原則

- 事件型別為封閉集合：僅允許 `delta` 與 `finish`。新增型別需經審核並更新本文件與前端相容性。
- 結束語義：`finish` 僅出現一次、且為最後一個事件。
- 相容性優先：所有輸出必須可被遵循 OpenAI Chat Completions 介面的用戶端直接解析。

## 錯誤處理（概述）

- 在串流開始前即發生的錯誤：回傳標準 HTTP 狀態碼與 JSON 錯誤物件。
- 串流過程中的致命錯誤：在可行情況下立即終止串流；錯誤內容的串流化目前不保證，之後若要支援需另行定義事件型別並評估相容性。

