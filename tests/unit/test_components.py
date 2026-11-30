"""StateMachine, PolicyEngine, DecisionRouter, ToolRegistry, ToolValidator, ExecutionLimiter, Deadline."""

import asyncio

import pytest

from app.agent.context import ExecutionContext
from app.agent.router import Decision, DecisionRouter
from app.agent.state_machine import ExecutionStatus as S
from app.agent.state_machine import StateMachine
from app.core.exceptions import ExecutionTimeout, InvalidTransition, LimitReached, PolicyViolation
from app.reliability.deadline import Deadline
from app.reliability.limits import ExecutionLimiter
from app.safety.action_validator import ActionValidator
from app.safety.allowlist import ToolAllowlist
from app.safety.approval import ApprovalManager
from app.safety.policy import PolicyEngine
from app.schemas.llm import LLMResponse, ToolCall
from app.tools import build_registry
from app.tools.validator import ToolValidator

INCIDENT = {"title": "orders-db degraded", "description": "replica lag 40s", "severity": "SEV2"}


# ---------------------------------------------------------------- StateMachine
@pytest.mark.parametrize(
    "current,new",
    [
        (S.CREATED, S.RUNNING),
        (S.RUNNING, S.WAITING_APPROVAL),
        (S.WAITING_APPROVAL, S.RUNNING),
        (S.WAITING_APPROVAL, S.TIMEOUT),
        (S.RUNNING, S.COMPLETED),
        (S.RUNNING, S.REJECTED),
        (S.RUNNING, S.RUNNING),
    ],
)
def test_allowed_transitions(current, new):
    ctx = ExecutionContext(objective="x", status=current)
    StateMachine.transition(ctx, new)
    assert ctx.status == new


@pytest.mark.parametrize(
    "current,new",
    [
        (S.CREATED, S.COMPLETED),
        (S.WAITING_APPROVAL, S.COMPLETED),
        (S.COMPLETED, S.RUNNING),
        (S.REJECTED, S.RUNNING),
        (S.TIMEOUT, S.TIMEOUT),
    ],
)
def test_forbidden_transitions(current, new):
    with pytest.raises(InvalidTransition):
        StateMachine.transition(ExecutionContext(objective="x", status=current), new)


# ---------------------------------------------------------------- DecisionRouter
def test_decision_router():
    assert (
        DecisionRouter.classify(LLMResponse(tool_calls=[ToolCall(id="a", name="x")])) is Decision.TOOL_CALLS
    )
    assert DecisionRouter.classify(LLMResponse(content="done")) is Decision.FINAL_ANSWER
    assert DecisionRouter.classify(LLMResponse(content="  ")) is Decision.MALFORMED


# ---------------------------------------------------------------- tools
def test_registry_policies_match_the_design(settings, db):
    registry = build_registry(settings, db)
    assert registry.names() == ["search_knowledge_base", "get_service_status", "create_incident"]
    kb, status, incident = (registry.get(n).definition for n in registry.names())
    assert (kb.access, kb.requires_approval, kb.idempotent) == ("read", False, False)
    assert (status.access, status.requires_approval) == ("read", False)
    assert (incident.access, incident.requires_approval, incident.idempotent) == ("write", True, True)
    assert (incident.timeout_seconds, incident.max_retries) == (10.0, 0)
    with pytest.raises(ValueError):
        registry.register(registry.get("create_incident"))  # no duplicate registrations


def test_policies_are_configurable(settings, db):
    s = settings.model_copy(update={"search_kb_timeout_seconds": 1.5, "search_kb_max_retries": 4})
    kb = build_registry(s, db).get("search_knowledge_base").definition
    assert (kb.timeout_seconds, kb.max_retries) == (1.5, 4)


def test_tool_validator(settings, db):
    d = build_registry(settings, db).get("create_incident").definition
    args, err = ToolValidator.validate_input(d, {**INCIDENT, "severity": "HIGH"})
    assert args is None and "severity" in err
    out, err = ToolValidator.validate_output(
        d, {"incident_id": "nope", "status": "open", "title": "t", "severity": "SEV2"}
    )
    assert out is None and "incident_id" in err


# ---------------------------------------------------------------- PolicyEngine
def _policy(settings, db):
    approvals = ApprovalManager(db.approvals, 60)
    return PolicyEngine(ActionValidator(ToolAllowlist(build_registry(settings, db))), approvals), approvals


def _ctx(db):
    ctx = ExecutionContext(objective="x")
    db.executions.save(ctx)
    return ctx


def test_policy_read_tool_executes_and_unknown_tool_is_denied(settings, db):
    policy, _ = _policy(settings, db)
    ctx = _ctx(db)
    assert (
        policy.evaluate(
            ctx, ToolCall(id="1", name="get_service_status", arguments={"service_name": "orders-db"})
        ).action
        == "execute"
    )
    denied = policy.evaluate(ctx, ToolCall(id="2", name="rm_rf"))
    assert denied.action == "deny" and denied.outcome.error_type == "unknown_tool"


def test_policy_write_tool_needs_exact_approved_payload(settings, db):
    policy, approvals = _policy(settings, db)
    ctx = _ctx(db)
    call = ToolCall(id="3", name="create_incident", arguments=INCIDENT)
    assert policy.evaluate(ctx, call).action == "await_approval"

    approval, created = approvals.request(ctx, call)
    assert created and approvals.request(ctx, call) == (approval, False)  # one approval per call
    approvals.resolve(ctx.id, approval["id"], True, "alex", None)
    assert policy.evaluate(ctx, call).action == "execute"

    tampered = call.model_copy(update={"arguments": {**INCIDENT, "severity": "SEV4"}})
    with pytest.raises(PolicyViolation):
        policy.evaluate(ctx, tampered)


# ---------------------------------------------------------------- ExecutionLimiter, Deadline
def test_execution_limiter():
    limiter = ExecutionLimiter(max_steps=2, max_seconds=10)
    ctx = ExecutionContext(objective="x", step=2)
    with pytest.raises(LimitReached):
        limiter.check_before_step(ctx, limiter.deadline_for(ctx))
    ctx = ExecutionContext(objective="x", active_seconds=10)  # budget already used up
    with pytest.raises(ExecutionTimeout):
        limiter.check_before_step(ctx, limiter.deadline_for(ctx))


async def test_deadline_distinguishes_own_timeout_from_execution_deadline():
    with pytest.raises(TimeoutError):  # the call's own timeout, deadline still far away
        await Deadline(10).run(asyncio.sleep(1), 0.01, "x")
    with pytest.raises(ExecutionTimeout):  # the execution deadline is the tighter bound
        await Deadline(0.01).run(asyncio.sleep(1), 5, "x")
