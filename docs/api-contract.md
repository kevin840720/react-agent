Endpoints

GET /v1/models
- 200: { data: [{ id: "react", object: "model" }, ...] }

POST /v1/chat/completions
- Input (subset of OpenAI): { model, messages, stream?, tools?, tool_choice? }
- Output:
  - JSON: OpenAI-compatible ChatCompletion
  - SSE: stream of ChatCompletionChunk frames, ending with `data: [DONE]`

Semantics
- Backend emits `tool_calls` only (no tool execution). Frontend MCP server handles actual I/O.
- If last message has role:"tool", backend returns a synthesized final answer.
- Max 3 tool rounds per turn; otherwise finalize.
- Timeout: 60s default (configurable `REQUEST_TIMEOUT`).

HTTP Status
- 200/207 stream, 400 invalid input, 500 server error, 504 timeout.

