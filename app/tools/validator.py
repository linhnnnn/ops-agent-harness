"""ToolValidator: validates tool input before execution and tool output after execution."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ValidationError

from app.tools.base import ToolDefinition


def format_errors(e: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(str(p) for p in err['loc']) or '<root>'}: {err['msg']}" for err in e.errors()[:10]
    )


class ToolValidator:
    @staticmethod
    def validate_input(
        definition: ToolDefinition, arguments: dict[str, Any]
    ) -> tuple[BaseModel | None, str | None]:
        try:
            return definition.input_schema.model_validate(arguments), None
        except ValidationError as e:
            return None, f"Invalid arguments: {format_errors(e)}"

    @staticmethod
    def validate_output(definition: ToolDefinition, raw: Any) -> tuple[dict[str, Any] | None, str | None]:
        """Invalid output is reported as an error, never passed on as a successful result."""
        try:
            data = raw.model_dump(mode="json") if isinstance(raw, BaseModel) else raw
            return definition.output_schema.model_validate(data).model_dump(mode="json"), None
        except ValidationError as e:
            return None, f"Tool returned invalid output: {format_errors(e)}"
