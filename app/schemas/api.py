"""REST API request/response models."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from app.agent.state_machine import ExecutionStatus


class CreateExecutionRequest(BaseModel):
    objective: str = Field(min_length=3, max_length=4000)


class ResolveApprovalRequest(BaseModel):
    decision: Literal["approve", "reject"]
    reason: str | None = Field(None, max_length=1000)


class ExecutionView(BaseModel):
    id: str
    objective: str
    status: ExecutionStatus
    steps: int
    tool_calls: int
    input_tokens: int
    output_tokens: int
    active_seconds: float
    approval_wait_seconds: float
    final_answer: str | None
    error: str | None
    pending_approval: dict[str, Any] | None = None
