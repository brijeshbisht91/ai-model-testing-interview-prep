"""Tiny agent-shaped harness for interview discussions (tool routing + tests)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class ToolCall:
    name: str
    args: dict[str, str]


def parse_tool_intent(user_text: str) -> ToolCall | None:
    """
    Extremely small 'router' demo: if user asks for weather in a city, route to weather tool.
    Real agents use LLM function calling; this stub is for unit tests / teaching.
    """
    m = re.search(r"weather\s+in\s+([A-Za-z\s]+)", user_text, flags=re.I)
    if m:
        city = m.group(1).strip()
        return ToolCall(name="weather.lookup", args={"city": city})
    return None


def run_stub_agent(
    user_text: str,
    tools: dict[str, Callable[[dict[str, str]], str]],
) -> str:
    intent = parse_tool_intent(user_text)
    if intent is None:
        return "NO_TOOL: respond with general knowledge (not grounded to a tool)."
    fn = tools.get(intent.name)
    if fn is None:
        return f"ERROR: unknown tool {intent.name!r}"
    return fn(intent.args)
