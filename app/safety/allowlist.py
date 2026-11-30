"""ToolAllowlist: only registered tools may be called; anything else the LLM asks for is refused."""

from __future__ import annotations

from app.tools.base import BaseTool
from app.tools.registry import ToolRegistry


class ToolAllowlist:
    def __init__(self, registry: ToolRegistry):
        self.registry = registry

    def resolve(self, name: str) -> BaseTool | None:
        return self.registry.get(name)

    def allowed(self) -> list[str]:
        return self.registry.names()
