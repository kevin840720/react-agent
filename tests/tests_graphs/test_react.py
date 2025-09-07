# -*- encoding: utf-8 -*-
"""
@File    :  test_react.py
@Time    :  2025/09/06 16:05:00
@Author  :  Kevin Wang
@Desc    :  Tests for LangGraphSimpleEngine (no mocks, real API).
"""

import os
from typing import Dict, Any, List

import pytest
from dotenv import load_dotenv

from conftest import SKIP_TESTS_USE_EXTERNAL_API_TESTS

load_dotenv()

from langchain.tools import tool
from graphs.types import ChatPayload, Message


@tool("dummy_tool")
def dummy_tool(input:str) -> str:
    """Always returns a fixed dummy reply"""
    return "DUMMY_REPLY"


class FakeMCPAdapter:
    async def get_langchain_tools(self) -> List[Any]:
        return [dummy_tool]


@pytest.mark.skipif(SKIP_TESTS_USE_EXTERNAL_API_TESTS, reason="External API tests are disabled")
class TestReActEngine:
    @pytest.mark.asyncio
    async def test_arun_with_events_dummy_mcp_tool(self) -> None:
        if not os.getenv("OPENAI_API_KEY"):
            pytest.skip("OPENAI_API_KEY not set in environment")

        from graphs.react import ReActEngine

        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        engine = ReActEngine(model_name=model, temperature=0.0, mcp_adapter=FakeMCPAdapter())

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

        from graphs.react import ReActEngine

        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        engine = ReActEngine(model_name=model, temperature=0.0, mcp_adapter=FakeMCPAdapter())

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
