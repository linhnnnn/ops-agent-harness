"""Tracer: records every execution event to the `steps` table (queryable history) and the JSON log."""

from __future__ import annotations

import json
from typing import Any

from app.agent.context import ExecutionContext
from app.core.logging import log
from app.database.repositories import StepRepository


class Tracer:
    def __init__(self, steps: StepRepository):
        self.steps = steps

    def record(self, ctx: ExecutionContext, type_: str, **payload: Any) -> None:
        payload = json.loads(json.dumps(payload, default=str))
        self.steps.add(ctx.id, ctx.step, type_, payload)
        log.info(type_, execution_id=ctx.id, step=ctx.step, **payload)
