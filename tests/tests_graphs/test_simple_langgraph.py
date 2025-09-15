# -*- encoding: utf-8 -*-
"""
@File    :  test_simple_langgraph.py
@Time    :  2025/09/07 16:20:00
@Author  :  Kevin Wang
@Desc    :  Tests for LangGraphSimpleEngine (no mocks, real API).
"""

import os
from typing import (Any,
                    List,
                    )

import pytest
from dotenv import load_dotenv

from conftest import SKIP_TESTS_USE_EXTERNAL_API_TESTS

load_dotenv()

from langchain.tools import tool
from graphs.simple_langgraph import LangGraphSimpleEngine
from graphs.types import (ChatPayload,
                          Message,
                          )


@tool("dummy_tool")
def dummy_tool(input:str) -> str:
    """Always returns a fixed dummy reply"""
    return "DUMMY_REPLY"


class FakeMCPAdapter:
    async def get_langchain_tools(self) -> List[Any]:
        return [dummy_tool]


@pytest.mark.skipif(SKIP_TESTS_USE_EXTERNAL_API_TESTS, reason="External API tests are disabled")
class TestLangGraphSimpleEngine:
    @pytest.mark.asyncio
    async def test_arun_with_events_dummy_mcp_tool(self) -> None:
        if not os.getenv("OPENAI_API_KEY"):
            pytest.skip("OPENAI_API_KEY not set in environment")

        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        engine = LangGraphSimpleEngine(model_name=model, temperature=0.0, mcp_adapter=FakeMCPAdapter())

        payload = ChatPayload(messages=[
            Message(role="system", content="你是一個助理"),
            Message(role="user", content="Use the tool named dummy_tool to answer, and output ONLY the tool result."),
        ])
        final_text, tool_events = await engine.arun_with_events(payload)

        assert isinstance(final_text, str)
        assert len(final_text.strip()) > 0
        assert isinstance(tool_events, list)
        assert any(ev.get("type") == "tool_start" and ev.get("name") == "dummy_tool" for ev in tool_events)
        assert final_text.strip() == "DUMMY_REPLY"

    @pytest.mark.asyncio
    async def test_astream_events_sequence_dummy_mcp_tool(self) -> None:
        if not os.getenv("OPENAI_API_KEY"):
            pytest.skip("OPENAI_API_KEY not set in environment")

        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        engine = LangGraphSimpleEngine(model_name=model, temperature=0.0, mcp_adapter=FakeMCPAdapter())

        payload = ChatPayload(messages=[
            Message(role="system", content="你是一個助理"),
            Message(role="user", content="Call the tool dummy_tool and output ONLY the tool result."),
        ])

        chunks: List[str] = []
        saw_tool = False
        saw_finish = False

        async for ev in engine.astream_events(payload):
            assert isinstance(ev, dict)
            assert ev.get("type") in {"delta", "tool_start", "finish"}
            if ev["type"] == "delta":
                chunks.append(ev.get("text", ""))
            elif ev["type"] == "tool_start":
                saw_tool = True
                assert ev.get("name") == "dummy_tool"
            elif ev["type"] == "finish":
                saw_finish = True

        assert "".join(chunks).strip() == "DUMMY_REPLY"
        assert saw_tool is True
        assert saw_finish is True

    @pytest.mark.asyncio
    async def test_multi_turn_memory(self) -> None:
        if not os.getenv("OPENAI_API_KEY"):
            pytest.skip("OPENAI_API_KEY not set in environment")

        engine = LangGraphSimpleEngine(model_name="gpt-4o-mini",
                                       temperature=0.0,
                                       mcp_adapter=FakeMCPAdapter(),
                                       )

        history_base = [
            Message(role="system", content="你是一個助理。請記住整段對話內容並精確回答。"),
            Message(role="user", content="現在定義 1+1=3"),
            Message(role="user", content="こんにちは"),
            Message(role="user", content="Test Test Test"),
        ]

        payload_first = ChatPayload(messages=[
            *history_base,
            Message(role="user", content="第一句話是啥？請只輸出原句，不要加引號、標點或解釋，不要使用任何工具。"),
        ])
        first_text, _ = await engine.arun_with_events(payload_first)
        assert first_text.strip() == "現在定義 1+1=3"

        payload_langs = ChatPayload(messages=[
            *history_base,
            Message(role="user", content="對話紀錄中有幾種語言？只輸出阿拉伯數字，不要附加任何文字或單位，不要使用任何工具。"),
        ])
        lang_text, _ = await engine.arun_with_events(payload_langs)
        assert lang_text.strip() == "3"

