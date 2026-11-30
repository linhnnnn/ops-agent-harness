"""get_service_status (read): current status from the mock monitoring snapshots.

Deterministic faults, to exercise error handling:
  * ``flaky-*``  fail with a transient error on the first 2 calls, then succeed
  * ``slow-*``   hang longer than any timeout
  * ``broken-*`` return output that violates the output schema
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from typing import Any

from app.core.exceptions import ToolError, TransientToolError
from app.schemas.tools import ServiceStatusInput, ServiceStatusOutput
from app.tools.base import BaseTool, ToolContext, ToolDefinition


def definition(timeout_seconds: float, max_retries: int) -> ToolDefinition:
    return ToolDefinition(
        name="get_service_status",
        description="Get the current status (HEALTHY, DEGRADED, DOWN), latency, error rate and owner of a service.",
        input_schema=ServiceStatusInput,
        output_schema=ServiceStatusOutput,
        access="read",
        requires_approval=False,
        timeout_seconds=timeout_seconds,
        max_retries=max_retries,
    )


class ServiceStatusTool(BaseTool):
    def __init__(
        self, services: list[dict[str, Any]], snapshots: list[dict[str, Any]], definition: ToolDefinition
    ):
        super().__init__(definition)
        self.services = {s["name"]: s for s in services}
        self.latest: dict[str, dict[str, Any]] = {}
        for snap in sorted(snapshots, key=lambda s: s["checked_at"]):  # latest snapshot = current status
            self.latest[snap["service_name"]] = snap
        self.calls: dict[str, int] = defaultdict(int)

    async def run(self, args: ServiceStatusInput, ctx: ToolContext) -> dict[str, Any]:
        name = args.service_name
        self.calls[name] += 1
        if name.startswith("slow-"):
            await asyncio.sleep(3600)
        if name.startswith("flaky-") and self.calls[name] <= 2:
            raise TransientToolError(f"monitoring backend timeout for {name} (call {self.calls[name]})")
        if name.startswith("broken-"):
            return {"service_name": name, "status": "???", "error_rate": 7}
        if name not in self.services or name not in self.latest:
            raise ToolError(f"service '{name}' not found. Known services: {', '.join(sorted(self.services))}")
        svc = self.services[name]
        return {**self.latest[name], "tier": svc["tier"], "owner_team": svc["owner_team"]}
