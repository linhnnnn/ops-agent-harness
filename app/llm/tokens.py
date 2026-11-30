"""TokenTracker: accumulates token usage per execution from provider usage metadata."""

from __future__ import annotations

from app.agent.context import ExecutionContext
from app.schemas.llm import LLMResponse


class TokenTracker:
    @staticmethod
    def record(ctx: ExecutionContext, response: LLMResponse) -> None:
        ctx.input_tokens += response.input_tokens
        ctx.output_tokens += response.output_tokens

    @staticmethod
    def summary(ctx: ExecutionContext) -> dict[str, int]:
        return {
            "input_tokens": ctx.input_tokens,
            "output_tokens": ctx.output_tokens,
            "total_tokens": ctx.input_tokens + ctx.output_tokens,
        }
