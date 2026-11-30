"""ToolRegistry: register and look up tools. Adding a tool never requires changing the agent core."""

from __future__ import annotations

from typing import Any

from app.tools.base import BaseTool


class ToolRegistry:
    def __init__(self, tools: list[BaseTool] | None = None):
        self._tools: dict[str, BaseTool] = {}
        for tool in tools or []:
            self.register(tool)

    def register(self, tool: BaseTool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"tool {tool.name!r} is already registered")
        self._tools[tool.name] = tool

    def get(self, name: str) -> BaseTool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools)

    def llm_specs(self) -> list[dict[str, Any]]:
        return [t.definition.llm_spec() for t in self._tools.values()]
