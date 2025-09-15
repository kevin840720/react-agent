from __future__ import annotations

from langchain.tools import tool


@tool("get_weather", return_direct=False)
def get_weather(location: str) -> str:
    """Get the current weather for a city. Example: location="Taipei".

    This is a stub tool for MVP. Replace with real provider later.
    """
    loc = (location or "").strip() or "Unknown"
    return f"Weather at {loc}: sunny 28°C, humidity 70%, wind 5 m/s."

