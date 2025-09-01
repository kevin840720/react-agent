規格 v0.2（精簡）

目標
- OpenWebUI 前端，後端僅提供 /v1/models、/v1/chat/completions。
- 推理用 LangGraph ReAct（此版提供輕量 stub，未執行工具）。
- 全鏈路監控用 LangSmith（以可選 hooks 實作）。
- 支援 SSE 串流。工具由前端掛載（MCP/mcpo），後端只輸出 tool_calls。

範圍
- 使用者：單人、併發 ≤ 3
- 任務：網搜、摘要、程式助理、內部筆記
- 不做：RBAC、多租、審計報表

架構（簡）
User → OpenWebUI
  ├─ 對話 → Agent API (/v1/*)  ← LangGraph(ReAct)
  └─ 工具 → MCP/mcpo Tool Server
      ↑
   LangSmith（收集 traces/spans/metrics，後端送）

API（只這兩個）
- GET /v1/models：回傳可用 id（如 react、react-quality）
- POST /v1/chat/completions：輸入 model, messages；可選 stream:true、tools、tool_choice:"auto"。
  - 回應：OpenAI 相容 JSON 或 SSE；SSE 以 data: [DONE] 結束。
  - 工具：只輸出 tool_calls，不做 I/O。

LangGraph（ReAct）
- 流程：思考 → tool_calls → 接收 role:"tool" → 最終答覆
- 鏈長：≤3 次工具呼叫/回合
- 超時：整請求 60s（可配），工具由前端處理
- 模型路由：react / react-quality

LangSmith（監控）
- 追蹤：為每次 /v1/chat/completions 建立 trace，節點級 span（思考、生成、tool 解析）
- 標籤：user_id、session_id、model_id、tool_name
- 指標：P50/P95 延遲、工具失敗率、token 用量
- 匯出策略：錯誤與 >15s 請求加註 error/slow tag

錯誤處理
- 採 FastAPI 內建，回 400/500/504 等典型狀態。

