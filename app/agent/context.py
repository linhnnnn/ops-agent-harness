"""ExecutionContext: everything about one execution. It is the LangGraph state and is checkpointed after every
node, so a paused execution can be resumed by any process."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from pydantic import BaseModel, Field

from app.agent.state_machine import ExecutionStatus
from app.schemas.llm import Message, ToolCall


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


def utcnow() -> datetime:
    return datetime.now(UTC)


class ExecutionContext(BaseModel):
    id: str = Field(default_factory=lambda: new_id("exec"))
    objective: str
    status: ExecutionStatus = ExecutionStatus.CREATED
    messages: list[Message] = Field(default_factory=list)  # conversation history sent to the LLM
    pending_calls: list[ToolCall] = Field(default_factory=list)  # tool calls of the last LLM turn not yet run
    pending_approval_id: str | None = None
    step: int = 0  # LLM decisions made
    tool_call_count: int = 0
    read_calls: dict[str, int] = Field(default_factory=dict)  # identical read calls already executed
    repair_attempts: int = 0
    answer_checks: int = 0  # times the final answer was sent back as untrue
    input_tokens: int = 0
    output_tokens: int = 0
    active_seconds: float = 0.0  # time spent executing
    approval_wait_seconds: float = 0.0  # time spent waiting for a human (not part of the deadline)
    final_answer: str | None = None
    error: str | None = None
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)

    def call_key(self, call: ToolCall) -> str:
        """Stable id of a tool call across retries and resumes; used for approvals and idempotency."""
        return f"{self.id}:{call.seq}:{call.id}" if call.seq else f"{self.id}:{call.id}"
