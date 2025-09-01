React Agent API (v0.2)

Summary
- OpenAI-compatible API with only two endpoints: `GET /v1/models` and `POST /v1/chat/completions`.
- ReAct-style reasoning with tool_calls only (no tool I/O on backend). Up to 3 tool rounds.
- SSE streaming support, ends with `data: [DONE]`.
- LangSmith-style tracing hooks (optional via env), tagging by user/session/model and slow/error flags.

Quickstart
- Install: `pip install -r requirements.txt` (or use Pipenv).
- Run: `uvicorn src.app:app --reload --port 8000`.
- Test models: `curl localhost:8000/v1/models`.
- Chat JSON: POST to `/v1/chat/completions` with OpenAI schema; set `stream:true` for SSE.

Env
- `LANGSMITH_API_KEY` (optional)
- `LANGSMITH_PROJECT` (optional)
- `LANGSMITH_TRACING=true` (optional to enable tracing)
- `REQUEST_TIMEOUT=60` (per-request timeout)

Notes
- Tools are surfaced via `tool_calls` for the frontend MCP/mcpo server to execute.
- If the last message has `role:"tool"`, backend synthesizes a final answer.

