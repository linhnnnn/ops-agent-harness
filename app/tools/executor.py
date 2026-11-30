"""ToolExecutor: runs an already-validated action under the tool's policy: per-attempt timeout bounded by the
execution deadline, retries with backoff for retryable errors, idempotency for write tools, output validation."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel

from app.core.exceptions import ExecutionTimeout, ToolError, TransientToolError
from app.core.logging import log
from app.reliability.deadline import Deadline
from app.reliability.retry import retrying
from app.safety.idempotency import IdempotencyManager
from app.tools.base import BaseTool, ToolContext
from app.tools.validator import ToolValidator


class ToolOutcome(BaseModel):
    ok: bool
    output: dict[str, Any] | None = None
    # unknown_tool | malformed_arguments | invalid_arguments | repeated_call | timeout | transient_error
    # | tool_error | invalid_output | unexpected_error | rejected
    error_type: str | None = None
    error: str | None = None
    attempts: int = 0
    latency_ms: float = 0.0
    replayed: bool = False  # True when an idempotent write returned its earlier result

    @classmethod
    def failure(cls, error_type: str, error: str, attempts: int = 0) -> ToolOutcome:
        return cls(ok=False, error_type=error_type, error=error, attempts=attempts)

    def to_llm_content(self) -> str:
        if self.ok:
            return json.dumps(self.output, default=str)
        return json.dumps({"error": self.error_type, "message": self.error})


class ToolExecutor:
    def __init__(self, idempotency: IdempotencyManager, retry_base_delay_seconds: float):
        self.idempotency = idempotency
        self.retry_base_delay_seconds = retry_base_delay_seconds

    async def execute(
        self,
        tool: BaseTool,
        args: BaseModel,
        ctx: ToolContext,
        deadline: Deadline,
        on_retry: Callable[[dict], None] | None = None,
    ) -> ToolOutcome:
        start = time.perf_counter()
        d = tool.definition
        if d.idempotent and (previous := self.idempotency.lookup(ctx.call_key)) is not None:
            return ToolOutcome(ok=True, output=previous, replayed=True)

        outcome = await self._run_with_policy(tool, args, ctx, deadline, on_retry or (lambda _: None))
        if outcome.ok and d.idempotent:
            self.idempotency.record(ctx.call_key, d.name, outcome.output)
        outcome.latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return outcome

    async def _run_with_policy(
        self,
        tool: BaseTool,
        args: BaseModel,
        ctx: ToolContext,
        deadline: Deadline,
        on_retry: Callable[[dict], None],
    ) -> ToolOutcome:
        d = tool.definition

        def report(attempt: int, exc: BaseException, sleep: float) -> None:
            on_retry(
                {
                    "tool": d.name,
                    "attempt": attempt,
                    "delay_s": round(sleep, 3),
                    "error": str(exc) or type(exc).__name__,
                    "error_type": "timeout" if isinstance(exc, TimeoutError) else "transient_error",
                }
            )

        attempts = 0
        try:
            async for attempt in retrying(
                d.max_retries + 1,
                (TimeoutError, TransientToolError),
                deadline,
                self.retry_base_delay_seconds,
                5.0,
                report,
            ):
                with attempt:
                    attempts = attempt.retry_state.attempt_number
                    raw = await deadline.run(tool.run(args, ctx), d.timeout_seconds, f"tool call {d.name}")
        except ExecutionTimeout:
            raise
        except TimeoutError:
            return ToolOutcome.failure("timeout", f"Tool timed out after {d.timeout_seconds}s", attempts)
        except TransientToolError as e:
            return ToolOutcome.failure("transient_error", str(e), attempts)
        except ToolError as e:
            return ToolOutcome.failure("tool_error", str(e), attempts)
        except Exception as e:  # a bug in a tool is a controlled failure, not a crash
            log.exception("tool_unexpected_error", tool=d.name)
            return ToolOutcome.failure("unexpected_error", f"{type(e).__name__}: {e}", attempts)

        output, error = ToolValidator.validate_output(d, raw)
        if error:
            return ToolOutcome.failure("invalid_output", error, attempts)
        return ToolOutcome(ok=True, output=output, attempts=attempts)
