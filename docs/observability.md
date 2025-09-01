LangSmith Observability (Optional)

Env
- LANGSMITH_API_KEY
- LANGSMITH_PROJECT
- LANGSMITH_TRACING=true

Spans
- reasoning: model/tool selection and planning
- formatting: format OpenAI schema / chunks
- stream_chunk: per-chunk streaming

Tags
- user_id, session_id, model_id, tool_name (if applicable)
- slow_request=true if duration>15s
- error=true for failures

Metrics
- Latency P50/P95 (via external aggregation)
- Tool failure rate (tool spans with error)
- Token usage (rough proxy via char counts)

