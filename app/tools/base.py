"""BaseTool and ToolDefinition: a tool = metadata + input/output schema + execution policy + run()."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    input_schema: type[BaseModel]  # validated before execution; also the JSON schema sent to the LLM
    output_schema: type[BaseModel]  # validated after execution
    access: Literal["read", "write"]
    requires_approval: bool
    timeout_seconds: float
    max_retries: int
    idempotent: bool = False  # write tools: a repeated call returns the first result instead of writing again

    def llm_spec(self) -> dict[str, Any]:
        schema = self.input_schema.model_json_schema()
        schema.pop("additionalProperties", None)  # enforced by the harness; not every provider accepts it
        return {"name": self.name, "description": self.description, "parameters": schema}


@dataclass
class ToolContext:
    execution_id: str
    call_key: str  # "<execution_id>:<call_id>", stable across retries and resumes


class BaseTool(ABC):
    def __init__(self, definition: ToolDefinition):
        self.definition = definition

    @property
    def name(self) -> str:
        return self.definition.name

    @abstractmethod
    async def run(self, args: Any, ctx: ToolContext) -> BaseModel | dict[str, Any]:
        """Do the work. ``args`` is an instance of ``definition.input_schema``."""
