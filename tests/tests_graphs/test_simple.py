# -*- encoding: utf-8 -*-
"""
@File    :  test_simple.py
@Time    :  2025/09/06 11:54:38
@Author  :  Kevin Wang
@Desc    :  None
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
class TestSimpleEngine:
    @pytest.mark.asyncio
    async def test_arun_with_events_weather(self) -> None:
        """
        執行一次 SimpleEngine 並收集工具事件。
        斷言最終輸出為非空字串，且事件列表有效。
        """
        if not os.getenv("OPENAI_API_KEY"):
            pytest.skip("OPENAI_API_KEY not set in environment")

        # Late import to ensure conftest's sys.path change applies
        from graphs.simple import SimpleEngine

        engine = SimpleEngine(model_name="gpt-4o-mini", temperature=0.0, mcp_adapter=FakeMCPAdapter())
        payload = ChatPayload(messages=[
            Message(role="system", content="你是一個助理"),
            Message(role="user", content="Use the tool named dummy_tool to answer, and output ONLY the tool result."),
        ])
        final_text, tool_events = await engine.arun_with_events(payload)

        assert isinstance(final_text, str)
        assert len(final_text.strip()) > 0
        assert isinstance(tool_events, list)
        # If a tool was invoked, ensure it is our dummy tool and text matches
        assert any(ev.get("type") == "tool_start" and ev.get("name") == "dummy_tool" for ev in tool_events)
        assert final_text.strip() == "DUMMY_REPLY"

    @pytest.mark.asyncio
    async def test_astream_events_flow(self) -> None:
        """
        串流取得事件，驗證有 delta 與 finish。
        """
        if not os.getenv("OPENAI_API_KEY"):
            pytest.skip("OPENAI_API_KEY not set in environment")

        from graphs.simple import SimpleEngine

        engine = SimpleEngine(model_name="gpt-4o-mini", temperature=0.0, mcp_adapter=FakeMCPAdapter())
        payload = ChatPayload(messages=[
            Message(role="system", content="你是一個助理"),
            Message(role="user", content="Call the tool dummy_tool and output ONLY the tool result."),
        ])

        saw_delta = False
        saw_finish = False
        tool_events: List[Dict[str, Any]] = []
        chunks: List[str] = []

        async for ev in engine.astream_events(payload):
            assert isinstance(ev, dict)
            assert ev.get("type") in {"delta", "tool_start", "finish"}
            if ev["type"] == "delta":
                saw_delta = True
                chunks.append(ev.get("text", ""))
            elif ev["type"] == "tool_start":
                tool_events.append(ev)
            elif ev["type"] == "finish":
                saw_finish = True

        assert saw_delta, "Did not observe any delta tokens"
        assert saw_finish, "Did not observe finish event"
        # If tools were used, ensure it's our dummy tool
        assert any(ev.get("name") == "dummy_tool" for ev in tool_events)
        assert "".join(chunks).strip() == "DUMMY_REPLY"
