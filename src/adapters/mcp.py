from __future__ import annotations

from typing import List

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient

from logging_.logger import get_logger

logger = get_logger(__name__)

class MCPAdapter:
    """Very thin wrapper around MultiServerMCPClient.
    Example:
            {
            "math": {
                "command": "python",
                # Make sure to update to the full absolute path to your math_server.py file
                "args": ["/path/to/math_server.py"],
                "transport": "stdio",
            },
            "weather": {
                # Make sure you start your weather server on port 8000
                "url": "http://localhost:8000/mcp",
                "transport": "streamable_http",
            }
        }
    """

    def __init__(self,
                 servers:List[dict],
                 ):
        if not servers:
            raise ValueError("servers must be a non-empty list of MCP server specs")
        self._servers = servers
        self.client = MultiServerMCPClient(servers)

    async def get_langchain_tools(self) -> List[BaseTool]:
        tools = await self.client.get_tools()
        return tools