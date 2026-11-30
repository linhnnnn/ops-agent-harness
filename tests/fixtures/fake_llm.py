"""ScriptedLLM: a deterministic LLM for tests. Replays responses, raises errors or hangs on demand."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Callable
from typing import Any

from app.llm.base import BaseLLMProvider
from app.schemas.llm import LLMResponse, Message, ToolCall

Step = LLMResponse | BaseException | Callable[[list[Message]], LLMResponse]


def tool_call(tool: str, call_id: str | None = None, **arguments: Any) -> LLMResponse:
    return LLMResponse(
        tool_calls=[ToolCall(id=call_id or f"call_{uuid.uuid4().hex[:8]}", name=tool, arguments=arguments)]
    )


def final(text: str) -> LLMResponse:
    return LLMResponse(content=text, stop_reason="stop")


class ScriptedLLM(BaseLLMProvider):
    provider = "scripted"
    model = "scripted"

    def __init__(self, script: list[Step] | None = None, default: Step | None = None, delay_s: float = 0.0):
        self.script = list(script or [])
        self.default = default
        self.delay_s = delay_s
        self.calls: list[list[Message]] = []  # the history the LLM saw on each call

    async def complete(
        self, system: str, messages: list[Message], tools: list[dict[str, Any]]
    ) -> LLMResponse:
        self.calls.append([m.model_copy(deep=True) for m in messages])
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        step = self.script.pop(0) if self.script else self.default
        if step is None:
            return final("(script exhausted)")
        if isinstance(step, BaseException):
            raise step
        if callable(step):
            return step(messages)
        return step.model_copy(deep=True)
