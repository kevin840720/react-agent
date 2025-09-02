from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, AsyncGenerator, List, Optional


class Engine(ABC):
    """Abstract engine interface for chat completion backends."""

    def __init__(self, model: str, api_key: Optional[str] = None):
        self.model = model
        self._api_key = api_key

    @abstractmethod
    async def run(
        self,
        messages: List[Any],
        tools: Optional[List[Any]] = None,
        tool_choice: Optional[Any] = None,
    ) -> dict:  # OpenAI-style minimal response
        ...

    @abstractmethod
    async def run_stream(
        self,
        messages: List[Any],
        tools: Optional[List[Any]] = None,
        tool_choice: Optional[Any] = None,
        timeout_s: Optional[int] = None,
    ) -> AsyncGenerator[dict, None]:  # OpenAI-style stream chunks
        ...

