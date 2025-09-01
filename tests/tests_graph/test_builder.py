import asyncio
import json
import os
import types
import pytest

try:
    from langchain_core.messages import AIMessage
except Exception:  # pragma: no cover
    AIMessage = None  # type: ignore

from graph.builder import ReActEngine, BuildOptions

from conftest import SKIP_TESTS_USE_EXTERNAL_API_TESTS

pytestmark = pytest.mark.asyncio # 自動把整個檔案裡的測試函數都標記成 @pytest.mark.asyncio

class TestReActEngine:

    @classmethod
    def _has_openai(cls):
        return bool(os.getenv("OPENAI_API_KEY"))

    @pytest.mark.skipif(SKIP_TESTS_USE_EXTERNAL_API_TESTS, reason="Skipping OpenAI API test")
    async def test_run_real_no_tools_text_only(self):
        if not self._has_openai():
            pytest.skip("OPENAI_API_KEY not set; skipping real API test")

        engine = ReActEngine(BuildOptions(model="gpt-4o-mini"))
        out = await engine.run(messages=[
            {"role": "system", "content": "You are helpful and concise."},
            {"role": "user", "content": "Say hello in three words."},
        ])
        assert out.get("finish_reason") == "stop"
        assert isinstance(out.get("content"), str) and len(out["content"]) > 0

    # @pytest.mark.skipif(SKIP_TESTS_USE_EXTERNAL_API_TESTS, reason="Skipping OpenAI API test")
    # async def test_run_stream_real_no_tools_text_only(self):
    #     if not self._has_openai():
    #         pytest.skip("OPENAI_API_KEY not set; skipping real API test")

    #     engine = ReActEngine(BuildOptions(model="gpt-4o-mini"))
    #     acc = []
    #     async for ch in engine.run_stream(messages=[
    #         {"role": "system", "content": "You are helpful and concise."},
    #         {"role": "user", "content": "Say hello in three words."},
    #     ]):
    #         if "delta_content" in ch:
    #             acc.append(ch["delta_content"]) 
    #         if ch.get("finish_reason"):
    #             break
    #     text = "".join(acc).strip()
    #     assert len(text) > 0

    # # ----------------------
    # # 工具模擬（以加法為例）
    # # 使用 monkeypatch 取代 _build_graph，讓測試不依賴模型是否選用工具
    # # ----------------------

    # def _make_tools_add(self):
    #     return [{
    #         "type": "function",
    #         "function": {
    #             "name": "add",
    #             "description": "Add two numbers",
    #             "parameters": {
    #                 "type": "object",
    #                 "properties": {
    #                     "a": {"type": "number"},
    #                     "b": {"type": "number"}
    #                 },
    #                 "required": ["a", "b"]
    #             }
    #         }
    #     }]

    # class _FakeGraph:
    #     def __init__(self, states):
    #         self._states = states
    #     async def astream(self, *_a, **_k):
    #         for st in self._states:
    #             await asyncio.sleep(0)
    #             yield st

    # def _ai_with_add_tool_calls(self):
    #     if AIMessage is None:
    #         pytest.skip("langchain-core not available")
    #     msg = AIMessage(content="")
    #     msg.tool_calls = [{
    #         "id": "call_add",
    #         "name": "add",
    #         "args": {"a": 2, "b": 3},
    #     }]
    #     return msg

    # @pytest.mark.skipif(SKIP_TESTS_USE_EXTERNAL_API_TESTS, reason="Skipping OpenAI API test")
    # async def test_run_with_add_tool_emits_tool_calls(self, monkeypatch):
    #     if AIMessage is None:
    #         pytest.skip("langchain-core not available")

    #     async def fake_build_graph(self, _tools):
    #         return self._FakeGraph(states=[{"messages": [self._ai_with_add_tool_calls()]}])

    #     # 綁定成為實例方法
    #     monkeypatch.setattr(ReActEngine, "_build_graph", fake_build_graph, raising=False)

    #     engine = ReActEngine(BuildOptions(model="dummy"))
    #     tools = self._make_tools_add()
    #     out = await engine.run(messages=[{"role": "user", "content": "請用 add 計算 2+3"}], tools=tools)
    #     assert out.get("finish_reason") == "tool_calls"
    #     assert "tool_calls" in out and len(out["tool_calls"]) == 1
    #     call = out["tool_calls"][0]
    #     assert call["function"]["name"] == "add"
    #     args = json.loads(call["function"]["arguments"])
    #     assert args == {"a": 2, "b": 3}

    # @pytest.mark.skipif(SKIP_TESTS_USE_EXTERNAL_API_TESTS, reason="Skipping OpenAI API test")
    # async def test_run_stream_with_add_tool_emits_tool_calls(self, monkeypatch):
    #     if AIMessage is None:
    #         pytest.skip("langchain-core not available")

    #     async def fake_build_graph(self, _tools):
    #         return self._FakeGraph(states=[{"messages": [self._ai_with_add_tool_calls()]}])

    #     monkeypatch.setattr(ReActEngine, "_build_graph", fake_build_graph, raising=False)

    #     engine = ReActEngine(BuildOptions(model="dummy"))
    #     tools = self._make_tools_add()
    #     chunks = []
    #     async for ch in engine.run_stream(messages=[{"role": "user", "content": "計算 2+3"}], tools=tools):
    #         chunks.append(ch)
    #     assert any("tool_calls" in c for c in chunks)
    #     assert chunks[-1].get("finish_reason") == "tool_calls"
