"""ActionValidator: is the action the LLM proposed allowed and well-formed?"""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel

from app.safety.allowlist import ToolAllowlist
from app.schemas.llm import ToolCall
from app.tools.base import BaseTool
from app.tools.executor import ToolOutcome
from app.tools.validator import ToolValidator


@dataclass
class ValidatedAction:
    tool: BaseTool
    args: BaseModel


class ActionValidator:
    def __init__(self, allowlist: ToolAllowlist):
        self.allowlist = allowlist

    def validate(self, call: ToolCall) -> ValidatedAction | ToolOutcome:
        """Returns the validated action, or a failure outcome that is sent back to the LLM."""
        tool = self.allowlist.resolve(call.name)
        if tool is None:
            return ToolOutcome.failure(
                "unknown_tool",
                (f"Unknown tool '{call.name}'. Allowed tools: {', '.join(self.allowlist.allowed())}"),
            )
        if call.parse_error:
            return ToolOutcome.failure(
                "malformed_arguments",
                (
                    f"Arguments are not valid JSON ({call.parse_error}). Send a JSON object matching the schema."
                ),
            )
        args, error = ToolValidator.validate_input(tool.definition, call.arguments)
        if error:
            return ToolOutcome.failure("invalid_arguments", error)
        return ValidatedAction(tool, args)
