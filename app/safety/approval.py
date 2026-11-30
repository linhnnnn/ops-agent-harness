"""ApprovalManager: creates approval requests and records human decisions.

Rules: the LLM can never approve (decisions only come through resolve()); a decision is made at most once;
only the exact approved payload may run (payload hash); a request expires after APPROVAL_EXPIRY_SECONDS.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Literal

from app.agent.context import ExecutionContext, utcnow
from app.core.exceptions import ApprovalConflict
from app.database.repositories import ApprovalRepository, aware
from app.schemas.llm import ToolCall


def payload_hash(tool_name: str, arguments: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps([tool_name, arguments], sort_keys=True, default=str).encode()
    ).hexdigest()


@dataclass
class Resolution:
    status: Literal["approved", "rejected", "expired"]
    approval: dict[str, Any]
    wait_seconds: float


class ApprovalManager:
    def __init__(self, approvals: ApprovalRepository, expiry_seconds: float):
        self.approvals = approvals
        self.expiry_seconds = expiry_seconds

    def get(self, approval_id: str) -> dict[str, Any] | None:
        return self.approvals.get(approval_id)

    def for_call(self, ctx: ExecutionContext, call: ToolCall) -> dict[str, Any] | None:
        return self.approvals.get_for_call(ctx.call_key(call))

    def request(self, ctx: ExecutionContext, call: ToolCall) -> tuple[dict[str, Any], bool]:
        """Return (approval, created). Idempotent per tool call, because the approval node re-runs on resume."""
        existing = self.for_call(ctx, call)
        if existing:
            return existing, False
        return self.approvals.create(
            ctx.id,
            ctx.call_key(call),
            call.name,
            call.arguments,
            payload_hash(call.name, call.arguments),
            self.expiry_seconds,
        ), True

    def resolve(
        self, execution_id: str, approval_id: str, approved: bool, actor: str, reason: str | None
    ) -> Resolution:
        approval = self.approvals.get(approval_id)
        if approval is None or approval["execution_id"] != execution_id:
            raise ApprovalConflict(f"approval {approval_id} not found for execution {execution_id}")
        wait = (utcnow() - aware(approval["requested_at"])).total_seconds()
        if approval["status"] == "pending" and utcnow() > aware(approval["expires_at"]):
            if self.approvals.resolve(approval_id, "expired", "system", "approval expired"):
                return Resolution("expired", self.approvals.get(approval_id), wait)
        status = "approved" if approved else "rejected"
        if not self.approvals.resolve(approval_id, status, actor, reason):
            raise ApprovalConflict(f"approval {approval_id} was already resolved ({approval['status']})")
        return Resolution(status, self.approvals.get(approval_id), wait)

    @staticmethod
    def matches(approval: dict[str, Any], call: ToolCall) -> bool:
        """True if the call about to run is exactly the payload that was approved."""
        return payload_hash(call.name, call.arguments) == approval["payload_hash"]
