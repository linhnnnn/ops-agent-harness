"""create_incident (write, requires approval, idempotent): inserts into the mock incident system (SQLite)."""

from __future__ import annotations

from typing import Any

from app.database.repositories import IncidentRepository
from app.schemas.tools import CreateIncidentInput, CreateIncidentOutput
from app.tools.base import BaseTool, ToolContext, ToolDefinition


def definition(timeout_seconds: float, max_retries: int) -> ToolDefinition:
    return ToolDefinition(
        name="create_incident",
        description=(
            "Create an incident in the incident-management system. Requires human approval. "
            "Check the service status and the severity policy first."
        ),
        input_schema=CreateIncidentInput,
        output_schema=CreateIncidentOutput,
        access="write",
        requires_approval=True,
        timeout_seconds=timeout_seconds,
        max_retries=max_retries,
        idempotent=True,
    )


class CreateIncidentTool(BaseTool):
    def __init__(self, incidents: IncidentRepository, definition: ToolDefinition):
        super().__init__(definition)
        self.incidents = incidents

    async def run(self, args: CreateIncidentInput, ctx: ToolContext) -> dict[str, Any]:
        return self.incidents.create(
            ctx.execution_id, ctx.call_key, args.title, args.description, args.severity
        )
