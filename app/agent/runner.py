"""AgentRunner: the entry point of the harness. Starts executions, records approval decisions, resumes them and
recovers executions whose process died."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

import structlog
from langgraph.errors import GraphRecursionError
from langgraph.types import Command

from app.agent.context import ExecutionContext
from app.agent.loop import AgentLoop
from app.agent.state_machine import ExecutionStatus, StateMachine
from app.core.config import Settings
from app.core.logging import log
from app.core.tracing import Tracer
from app.database.checkpoint import open_checkpointer
from app.database.repositories import Database
from app.llm.base import BaseLLMProvider
from app.llm.prompt import PromptManager
from app.llm.tokens import TokenTracker
from app.reliability.limits import ExecutionLimiter
from app.safety.action_validator import ActionValidator
from app.safety.allowlist import ToolAllowlist
from app.safety.approval import ApprovalManager
from app.safety.idempotency import IdempotencyManager
from app.safety.policy import PolicyEngine
from app.schemas.llm import Message
from app.tools.executor import ToolExecutor
from app.tools.registry import ToolRegistry

MAX_RECOVERIES = 3  # a run that keeps killing its process is failed instead of being retried forever


class AgentRunner:
    def __init__(
        self,
        llm: BaseLLMProvider,
        registry: ToolRegistry,
        db: Database,
        settings: Settings,
        checkpointer: Any = None,
    ):
        self.llm = llm
        self.registry = registry
        self.db = db
        self.settings = settings
        self.tracer = Tracer(db.steps)
        self.approvals = ApprovalManager(db.approvals, settings.approval_expiry_seconds)
        self.loop = AgentLoop(
            llm=llm,
            registry=registry,
            approvals=self.approvals,
            tracer=self.tracer,
            executions=db.executions,
            policy=PolicyEngine(ActionValidator(ToolAllowlist(registry)), self.approvals),
            executor=ToolExecutor(IdempotencyManager(db.idempotency), settings.tool_retry_base_delay_seconds),
            limiter=ExecutionLimiter(
                settings.max_agent_steps,
                settings.max_execution_seconds,
                settings.max_tool_calls,
                settings.max_total_tokens,
            ),
            settings=settings,
            prompt=PromptManager(),
        )
        self._checkpointer = checkpointer
        self._close: Callable[[], Awaitable[None]] | None = None
        self._graph: Any = None

    async def graph(self) -> Any:
        if self._graph is None:
            if self._checkpointer is None:
                self._checkpointer, self._close = await open_checkpointer(self.db.db_path)
            self._graph = self.loop.build().compile(checkpointer=self._checkpointer)
        return self._graph

    async def aclose(self) -> None:
        if self._close:
            await self._close()
        self._close = self._graph = self._checkpointer = None

    # ------------------------------------------------------------------ public API
    async def start(self, objective: str) -> ExecutionContext:
        ctx = ExecutionContext(objective=objective, messages=[Message(role="user", content=objective)])
        self.db.executions.save(ctx)
        self.tracer.record(
            ctx,
            "execution_created",
            objective=objective,
            provider=self.llm.provider,
            model=self.llm.model,
            prompt_version=self.loop.prompt.version,
        )
        return await self._invoke(ctx.id, {"ctx": ctx.model_dump(mode="json")})

    async def resolve(
        self,
        execution_id: str,
        approval_id: str,
        approved: bool,
        actor: str = "user",
        reason: str | None = None,
    ) -> ExecutionContext:
        """Record a human decision (approve / reject) and resume the execution. Raises ApprovalConflict."""
        result = self.approvals.resolve(execution_id, approval_id, approved, actor, reason)
        ctx = self.db.executions.get(execution_id)
        ctx.approval_wait_seconds = round(ctx.approval_wait_seconds + result.wait_seconds, 3)

        if result.status == "expired":
            StateMachine.transition(ctx, ExecutionStatus.TIMEOUT)
            ctx.error, ctx.pending_approval_id = "approval expired before a decision was made", None
            self.db.executions.save(ctx)
            self.tracer.record(ctx, "approval_expired", approval_id=approval_id)
            self._finished(ctx)
            return ctx

        self.db.executions.save(ctx)
        self.tracer.record(
            ctx,
            "approval_resolved",
            approval_id=approval_id,
            decision=result.status,
            actor=actor,
            reason=reason,
            wait_seconds=round(result.wait_seconds, 3),
        )
        if not self.db.executions.claim_for_resume(execution_id):  # resume exactly once
            return self.db.executions.get(execution_id)
        self.tracer.record(ctx, "execution_resumed")
        return await self._invoke(execution_id, Command(resume=approved))

    # ------------------------------------------------------------------ crash recovery
    @property
    def stale_after_seconds(self) -> float:
        """A live execution cannot be silent for longer than its deadline."""
        return self.settings.max_execution_seconds + 30

    async def recover_interrupted(self, stale_seconds: float | None = None) -> list[str]:
        """Continue every interrupted execution; returns the ids that were picked up."""
        stale = self.stale_after_seconds if stale_seconds is None else stale_seconds
        picked = []
        for execution_id in self.db.executions.interrupted(stale):
            try:
                await self.recover(execution_id, stale)
                picked.append(execution_id)
            except Exception:  # one broken run must not block the others
                log.exception("recovery_failed", execution_id=execution_id)
        return picked

    async def recover(self, execution_id: str, stale_seconds: float | None = None) -> ExecutionContext | None:
        """Continue one interrupted execution from its last checkpoint. Does nothing if it is not interrupted.

        The node that was running is run again from its start. That is safe for writes: the call key is in the
        checkpoint, so a write that already happened returns its earlier result.
        """
        stale = self.stale_after_seconds if stale_seconds is None else stale_seconds
        if not self.db.executions.claim_interrupted(execution_id, stale):
            return self.db.executions.get(execution_id)
        ctx = self.db.executions.get(execution_id)
        graph = await self.graph()
        snap = await graph.aget_state(self._config(execution_id))
        if snap.values:
            waited = ctx.approval_wait_seconds
            ctx = ExecutionContext.model_validate(snap.values["ctx"])
            ctx.approval_wait_seconds = waited

        attempts = sum(e["type"] == "execution_recovered" for e in self.db.steps.list(execution_id))
        if attempts >= MAX_RECOVERIES:
            return self._end(ctx, ExecutionStatus.FAILED, f"gave up after {attempts} recovery attempts")
        self.tracer.record(ctx, "execution_recovered", attempt=attempts + 1, next_node=list(snap.next))

        if not snap.values:  # died before the first checkpoint
            return await self._invoke(execution_id, {"ctx": ctx.model_dump(mode="json")})
        if not snap.next:  # the graph finished; only the record was not updated
            self.db.executions.save(ctx)
            if ctx.status.terminal:
                self._finished(ctx)
            return ctx
        approval = self.approvals.for_call(ctx, ctx.pending_calls[0]) if ctx.pending_calls else None
        if approval and approval["status"] == "expired":
            return self._end(ctx, ExecutionStatus.TIMEOUT, "approval expired before a decision was made")
        return await self._invoke(execution_id, None)  # continue from the checkpoint

    def _end(self, ctx: ExecutionContext, status: ExecutionStatus, error: str) -> ExecutionContext:
        if ctx.status != ExecutionStatus.RUNNING:
            StateMachine.transition(ctx, ExecutionStatus.RUNNING)
        StateMachine.transition(ctx, status)
        ctx.error, ctx.pending_approval_id = error, None
        self.db.executions.save(ctx)
        self._finished(ctx)
        return ctx

    # ------------------------------------------------------------------ internals
    def _config(self, execution_id: str) -> dict[str, Any]:
        # max_agent_steps is enforced by ExecutionLimiter; the recursion limit is only a backstop
        limit = (self.settings.max_agent_steps + self.settings.max_tool_calls) * 4 + 10
        return {"configurable": {"thread_id": execution_id}, "recursion_limit": limit}

    async def _invoke(self, execution_id: str, payload: Any) -> ExecutionContext:
        graph = await self.graph()
        cfg = self._config(execution_id)
        structlog.contextvars.bind_contextvars(execution_id=execution_id)
        recursion_hit = False
        try:
            await graph.ainvoke(payload, cfg)
        except GraphRecursionError:
            recursion_hit = True
        finally:
            structlog.contextvars.unbind_contextvars("execution_id")

        snap = await graph.aget_state(cfg)
        ctx = ExecutionContext.model_validate(snap.values["ctx"])
        if recursion_hit:
            StateMachine.transition(ctx, ExecutionStatus.LIMIT_REACHED)
            ctx.error = "graph recursion limit reached"
        elif snap.next:  # paused by interrupt() in the approval node
            StateMachine.transition(ctx, ExecutionStatus.WAITING_APPROVAL)
            ctx.pending_approval_id = self.approvals.for_call(ctx, ctx.pending_calls[0])["id"]
        self.db.executions.save(ctx)
        if ctx.status.terminal:
            self._finished(ctx)
        return ctx

    def _finished(self, ctx: ExecutionContext) -> None:
        self.tracer.record(
            ctx,
            "execution_finished",
            status=ctx.status.value,
            steps=ctx.step,
            tool_calls=ctx.tool_call_count,
            active_seconds=ctx.active_seconds,
            approval_wait_seconds=ctx.approval_wait_seconds,
            **TokenTracker.summary(ctx),
        )
