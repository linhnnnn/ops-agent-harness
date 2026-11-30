"""DecisionRouter: classifies what the LLM proposed and picks the next graph node."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from langgraph.graph import END

from app.agent.state_machine import ExecutionStatus
from app.schemas.llm import LLMResponse


class Decision(StrEnum):
    TOOL_CALLS = "tool_calls"  # run tools (possibly after approval)
    FINAL_ANSWER = "final_answer"  # finish
    MALFORMED = "malformed"  # nothing usable: ask the model again (bounded)


TRUNCATED = {"length", "max_tokens"}  # finish reasons: OpenAI-compatible "length", Gemini "MAX_TOKENS"


class DecisionRouter:
    @staticmethod
    def classify(response: LLMResponse) -> Decision:
        if response.tool_calls:
            return Decision.TOOL_CALLS
        if response.content.strip() and (response.stop_reason or "").lower() not in TRUNCATED:
            return Decision.FINAL_ANSWER
        return Decision.MALFORMED

    @staticmethod
    def after_agent(state: dict[str, Any]) -> str:
        ctx = state["ctx"]
        if ExecutionStatus(ctx["status"]).terminal:
            return END
        return "tools" if ctx["pending_calls"] else "agent"  # no calls and not finished = repair turn

    @staticmethod
    def after_tools(state: dict[str, Any]) -> str:
        ctx = state["ctx"]
        if ExecutionStatus(ctx["status"]).terminal:
            return END
        return "approval" if ctx["pending_calls"] else "agent"  # stopped at a call that needs approval
