from __future__ import annotations

from typing import Dict, Any, List

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
import httpx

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
                 servers:Dict[str,Any],
                 ):
        if not servers or not isinstance(servers, dict):
            raise ValueError("servers must be a non-empty dict of MCP server specs")
        self._servers = servers
        self.client = MultiServerMCPClient(servers)

    async def get_langchain_tools(self) -> List[BaseTool]:
        try:
            tools = await self.client.get_tools()
            return tools
        except* httpx.ConnectError as err_group:
            # Python 3.11+ 新增 except* 語法，專門處理「多個異步錯誤一起發生」的情況（ExceptionGroup）。
            # 這種狀況下，只能用 except* 來捕捉，不能用傳統的 except。
            # 這裡 err_group.exceptions 是所有子錯誤的列表，我們要逐一檢查內容。
            for e in err_group.exceptions:
                if "All connection attempts failed" in str(e):
                    logger.warning("No tools found, all connection attempts failed")
                else:
                    raise err_group
        return []
