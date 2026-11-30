"""StateMachine: the execution statuses and the only transitions allowed between them."""

from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING

from app.core.exceptions import InvalidTransition

if TYPE_CHECKING:
    from app.agent.context import ExecutionContext


class ExecutionStatus(StrEnum):
    CREATED = "CREATED"
    RUNNING = "RUNNING"
    WAITING_APPROVAL = "WAITING_APPROVAL"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"  # unrecoverable error (LLM unavailable, repair exhausted, policy violation)
    REJECTED = "REJECTED"  # the user rejected the proposed action
    TIMEOUT = "TIMEOUT"  # execution deadline reached, or the approval expired
    LIMIT_REACHED = "LIMIT_REACHED"  # max agent steps reached

    @property
    def terminal(self) -> bool:
        return self not in (
            ExecutionStatus.CREATED,
            ExecutionStatus.RUNNING,
            ExecutionStatus.WAITING_APPROVAL,
        )


S = ExecutionStatus
TRANSITIONS: dict[ExecutionStatus, set[ExecutionStatus]] = {
    S.CREATED: {S.RUNNING},
    S.RUNNING: {S.WAITING_APPROVAL, S.COMPLETED, S.FAILED, S.REJECTED, S.TIMEOUT, S.LIMIT_REACHED},
    S.WAITING_APPROVAL: {S.RUNNING, S.TIMEOUT},  # resumed after a decision, or the approval expired
    **{s: set() for s in S if s.terminal},  # terminal states are final
}


class StateMachine:
    @staticmethod
    def can(current: ExecutionStatus, new: ExecutionStatus) -> bool:
        return new == current and not current.terminal or new in TRANSITIONS[current]

    @staticmethod
    def transition(ctx: ExecutionContext, new: ExecutionStatus) -> None:
        if not StateMachine.can(ctx.status, new):
            raise InvalidTransition(f"{ctx.status} -> {new} is not allowed")
        ctx.status = new
