"""ExecutionLimiter: max agent steps, tool calls, tokens and the active-time deadline (approval wait is excluded)."""

from __future__ import annotations

from app.agent.context import ExecutionContext
from app.core.exceptions import ExecutionTimeout, LimitReached
from app.reliability.deadline import Deadline


class ExecutionLimiter:
    def __init__(
        self, max_steps: int, max_seconds: float, max_tool_calls: int = 20, max_tokens: int = 60_000
    ):
        self.max_steps = max_steps
        self.max_seconds = max_seconds
        self.max_tool_calls = max_tool_calls
        self.max_tokens = max_tokens

    def deadline_for(self, ctx: ExecutionContext) -> Deadline:
        """The remaining budget of this execution (active time already used is subtracted)."""
        return Deadline(self.max_seconds - ctx.active_seconds)

    def check_before_tool(self, ctx: ExecutionContext) -> None:
        if sum(m.role == "tool" for m in ctx.messages) >= self.max_tool_calls:
            raise LimitReached(f"max_tool_calls: reached {self.max_tool_calls} tool calls")

    def check_before_step(self, ctx: ExecutionContext, deadline: Deadline) -> None:
        if ctx.step >= self.max_steps:
            raise LimitReached(f"max_agent_steps: reached {self.max_steps} LLM decisions")
        if (used := ctx.input_tokens + ctx.output_tokens) >= self.max_tokens:
            raise LimitReached(f"max_total_tokens: used {used} of {self.max_tokens} tokens")
        if deadline.expired:
            raise ExecutionTimeout(f"execution deadline of {self.max_seconds}s reached")
