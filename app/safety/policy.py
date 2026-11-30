"""PolicyEngine: decides, independently of the LLM, what happens to each proposed tool call.

    deny            -> not allowed or malformed: the error goes back to the LLM
    execute         -> run it (read tools, or a write that a human approved with the exact same payload)
    await_approval  -> pause the execution until a human decides
    rejected        -> a human said no: stop the execution
A payload that differs from the approved one is a PolicyViolation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel

from app.agent.context import ExecutionContext
from app.core.exceptions import PolicyViolation
from app.safety.action_validator import ActionValidator, ValidatedAction
from app.safety.approval import ApprovalManager
from app.schemas.llm import ToolCall
from app.tools.base import BaseTool
from app.tools.executor import ToolOutcome


@dataclass
class PolicyDecision:
    action: Literal["deny", "execute", "await_approval", "rejected"]
    tool: BaseTool | None = None
    args: BaseModel | None = None
    outcome: ToolOutcome | None = None  # for deny / rejected
    approval: dict[str, Any] | None = None


class PolicyEngine:
    def __init__(self, validator: ActionValidator, approvals: ApprovalManager):
        self.validator = validator
        self.approvals = approvals

    def evaluate(self, ctx: ExecutionContext, call: ToolCall) -> PolicyDecision:
        checked = self.validator.validate(call)  # invalid calls never reach a human
        if not isinstance(checked, ValidatedAction):
            return PolicyDecision("deny", outcome=checked)
        if not checked.tool.definition.requires_approval:
            return PolicyDecision("execute", checked.tool, checked.args)

        approval = self.approvals.for_call(ctx, call)
        if approval is None or approval["status"] == "pending":
            return PolicyDecision("await_approval", checked.tool, checked.args, approval=approval)
        if approval["status"] != "approved":
            return PolicyDecision(
                "rejected",
                checked.tool,
                checked.args,
                approval=approval,
                outcome=ToolOutcome.failure(
                    "rejected", (f"Rejected by {approval['decided_by']}: {approval['reason'] or 'no reason'}")
                ),
            )
        if not self.approvals.matches(approval, call):
            raise PolicyViolation("the payload to execute differs from the approved payload")
        return PolicyDecision("execute", checked.tool, checked.args, approval=approval)
