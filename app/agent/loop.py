"""AgentLoop: the LLM-tool execution loop, built as a LangGraph state graph.

    START -> agent --(tool calls)--> tools --(done)--> agent --(final answer)--> END
              ^ |                      |
              +-+ (malformed: repair)  +--(needs approval)--> approval --interrupt()--> tools

The graph only sequences the steps. Every decision that matters is made by harness components:
ExecutionLimiter (steps/deadline), DecisionRouter, PolicyEngine (allowlist, validation, approval, exact payload),
ToolExecutor (timeouts, retries, idempotency, output validation) and StateMachine (legal status changes).
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from typing import Any, TypedDict

from langgraph.errors import GraphBubbleUp
from langgraph.graph import START, StateGraph
from langgraph.types import interrupt

from app.agent.context import ExecutionContext
from app.agent.context_window import ContextWindow
from app.agent.router import Decision, DecisionRouter
from app.agent.state_machine import ExecutionStatus, StateMachine
from app.core.config import Settings
from app.core.exceptions import (
    ExecutionTimeout,
    LimitReached,
    LLMError,
    LLMTransientError,
    MalformedLLMResponse,
    PolicyViolation,
)
from app.core.logging import log
from app.core.tracing import Tracer
from app.database.repositories import ExecutionRepository
from app.llm.base import BaseLLMProvider
from app.llm.prompt import PromptManager
from app.llm.tokens import TokenTracker
from app.reliability.deadline import Deadline
from app.reliability.limits import ExecutionLimiter
from app.reliability.retry import retrying
from app.safety.answer_check import check_answer
from app.safety.approval import ApprovalManager
from app.safety.policy import PolicyEngine
from app.schemas.llm import LLMResponse, Message, ToolCall
from app.tools.base import ToolContext
from app.tools.executor import ToolExecutor, ToolOutcome
from app.tools.registry import ToolRegistry

Step = Callable[[ExecutionContext, Deadline], Awaitable[None]]


class GraphState(TypedDict):
    ctx: dict[str, Any]  # ExecutionContext as JSON: checkpoint-safe and lossless


class AgentLoop:
    def __init__(
        self,
        *,
        llm: BaseLLMProvider,
        registry: ToolRegistry,
        policy: PolicyEngine,
        approvals: ApprovalManager,
        executor: ToolExecutor,
        limiter: ExecutionLimiter,
        tracer: Tracer,
        executions: ExecutionRepository,
        settings: Settings,
        prompt: PromptManager | None = None,
    ):
        self.llm = llm
        self.registry = registry
        self.policy = policy
        self.approvals = approvals
        self.executor = executor
        self.limiter = limiter
        self.tracer = tracer
        self.executions = executions
        self.settings = settings
        self.prompt = prompt or PromptManager()
        self.window = ContextWindow(settings.max_context_chars)

    def build(self) -> StateGraph:
        g = StateGraph(GraphState)
        g.add_node("agent", self._agent_node)
        g.add_node("tools", self._tools_node)
        g.add_node("approval", self._approval_node)
        g.add_edge(START, "agent")
        g.add_conditional_edges("agent", DecisionRouter.after_agent, ["tools", "agent", "__end__"])
        g.add_conditional_edges("tools", DecisionRouter.after_tools, ["agent", "approval", "__end__"])
        g.add_edge("approval", "tools")
        return g

    # ------------------------------------------------------------------ node wrapper
    async def _node(self, state: GraphState, step: Step) -> GraphState:
        """Load the context, apply the deadline, and turn failures into terminal statuses."""
        ctx = ExecutionContext.model_validate(state["ctx"])
        if stored := self.executions.get(ctx.id):  # approval wait is recorded outside the graph, by resolve()
            ctx.approval_wait_seconds = stored.approval_wait_seconds
        StateMachine.transition(ctx, ExecutionStatus.RUNNING)
        deadline = self.limiter.deadline_for(ctx)  # human approval wait is not part of it
        try:
            await step(ctx, deadline)
        except GraphBubbleUp:  # raised by interrupt(): LangGraph pauses the execution here
            raise
        except LimitReached as e:
            self._stop(ctx, ExecutionStatus.LIMIT_REACHED, str(e), "limit_reached")
        except ExecutionTimeout as e:
            self._stop(ctx, ExecutionStatus.TIMEOUT, str(e), "execution_timeout")
        except (LLMError, PolicyViolation) as e:
            self._fail(ctx, ExecutionStatus.FAILED, f"{type(e).__name__}: {e}", "execution_failed")
        except Exception as e:  # never leave an execution stuck in RUNNING
            log.exception("node_crashed", execution_id=ctx.id)
            self._fail(
                ctx, ExecutionStatus.FAILED, f"internal error: {type(e).__name__}: {e}", "execution_failed"
            )
        ctx.active_seconds = round(ctx.active_seconds + deadline.elapsed(), 3)
        self.executions.save(ctx)
        return {"ctx": ctx.model_dump(mode="json")}

    def _fail(self, ctx: ExecutionContext, status: ExecutionStatus, error: str, event: str) -> None:
        StateMachine.transition(ctx, status)
        ctx.error = error
        self.tracer.record(ctx, event, error=error)

    def _stop(self, ctx: ExecutionContext, status: ExecutionStatus, error: str, event: str) -> None:
        """A limit ended the run: say what was done before stopping."""
        done = [m.name for m in ctx.messages if m.role == "tool" and not m.is_error]
        ctx.final_answer = self.prompt.stop_summary(error, done, self._writes(ctx))
        ctx.pending_calls = []
        self._fail(ctx, status, error, event)

    def _writes(self, ctx: ExecutionContext) -> list[str]:
        """Write calls that succeeded in this execution, with their results."""
        out = []
        for m in ctx.messages:
            tool = self.registry.get(m.name) if m.role == "tool" and not m.is_error else None
            if tool and tool.definition.access == "write":
                out.append(f"{m.name} {m.content}")
        return out

    async def _agent_node(self, state: GraphState) -> GraphState:
        return await self._node(state, self._agent_step)

    async def _tools_node(self, state: GraphState) -> GraphState:
        return await self._node(state, self._tools_step)

    async def _approval_node(self, state: GraphState) -> GraphState:
        return await self._node(state, self._approval_step)

    # ------------------------------------------------------------------ agent: one LLM decision
    async def _agent_step(self, ctx: ExecutionContext, deadline: Deadline) -> None:
        self.limiter.check_before_step(ctx, deadline)
        ctx.step += 1
        try:
            response = await self._decide(ctx, deadline)
        except MalformedLLMResponse as e:
            return self._repair(ctx, str(e))

        decision = DecisionRouter.classify(response)
        if decision is Decision.MALFORMED:
            reason = "the response was cut off" if response.content.strip() else "the response was empty"
            return self._repair(ctx, reason)
        for i, call in enumerate(response.tool_calls):
            call.seq = f"{ctx.step}.{i}"
        ctx.messages.append(
            Message(
                role="assistant", content=response.content, tool_calls=response.tool_calls, meta=response.meta
            )
        )
        if decision is Decision.TOOL_CALLS:
            ctx.pending_calls = list(response.tool_calls)
        else:
            self._finish_answer(ctx, response.content)

    def _finish_answer(self, ctx: ExecutionContext, answer: str) -> None:
        """Accept the final answer, unless it contradicts the run: ask once more, then attach a correction."""
        problem = check_answer(answer, ctx.objective, ctx.messages, wrote=bool(self._writes(ctx)))
        if problem:
            self.tracer.record(ctx, "answer_check_failed", reason=problem)
            if not ctx.answer_checks:
                ctx.answer_checks += 1
                ctx.messages.append(Message(role="user", content=self.prompt.answer_correction(problem)))
                return
            answer = f"{answer}\n\n[harness check] Correction: {problem}."
        ctx.final_answer = answer
        StateMachine.transition(ctx, ExecutionStatus.COMPLETED)
        self.tracer.record(ctx, "final_answer", content=answer)

    async def _decide(self, ctx: ExecutionContext, deadline: Deadline) -> LLMResponse:
        """Call the LLM with bounded retries (exponential backoff) for timeouts, rate limits and 5xx."""
        attempts = self.settings.llm_max_retries + 1

        def report(attempt: int, exc: BaseException, sleep: float) -> None:
            self.tracer.record(ctx, "llm_retry", attempt=attempt, error=str(exc), delay_s=round(sleep, 3))

        try:
            async for attempt in retrying(attempts, (LLMTransientError,), deadline, 0.5, 8.0, report):
                with attempt:
                    return await self._llm_call(ctx, deadline, attempt.retry_state.attempt_number)
        except LLMTransientError as e:
            raise LLMTransientError(f"LLM unavailable after {attempts} attempts: {e}") from e
        raise AssertionError("unreachable")

    async def _llm_call(self, ctx: ExecutionContext, deadline: Deadline, attempt: int) -> LLMResponse:
        messages, shortened = self.window.view(ctx.messages)
        if shortened:
            self.tracer.record(ctx, "context_compacted", shortened_results=shortened)
        self.tracer.record(ctx, "llm_request", attempt=attempt, messages=len(messages))
        started = deadline.elapsed()
        try:
            response = await deadline.run(
                self.llm.complete(self.prompt.system_prompt(), messages, self.registry.llm_specs()),
                self.settings.llm_timeout_seconds,
                "LLM call",
            )
        except TimeoutError:
            raise LLMTransientError(
                f"LLM call timed out after {self.settings.llm_timeout_seconds}s"
            ) from None
        TokenTracker.record(ctx, response)
        self.tracer.record(
            ctx,
            "llm_decision",
            latency_ms=round((deadline.elapsed() - started) * 1000, 1),
            content=response.content,
            stop_reason=response.stop_reason,
            tool_calls=[c.model_dump(exclude={"raw_arguments"}) for c in response.tool_calls],
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
        )
        return response

    def _repair(self, ctx: ExecutionContext, reason: str) -> None:
        """Ask the model for a valid answer again, a bounded number of times."""
        ctx.repair_attempts += 1
        self.tracer.record(ctx, "llm_malformed", reason=reason, repair_attempt=ctx.repair_attempts)
        if ctx.repair_attempts > self.settings.max_repair_attempts:
            raise MalformedLLMResponse(f"giving up after {ctx.repair_attempts - 1} repair attempts: {reason}")
        ctx.messages.append(Message(role="user", content=self.prompt.repair_instruction(reason)))

    # ------------------------------------------------------------------ tools: apply policy, execute
    async def _tools_step(self, ctx: ExecutionContext, deadline: Deadline) -> None:
        """Run queued tool calls in order; stop (leaving it queued) at a call that still needs approval."""
        while ctx.pending_calls:
            self.limiter.check_before_tool(ctx)
            call = ctx.pending_calls[0]
            decision = self.policy.evaluate(ctx, call)
            if decision.action == "await_approval":
                return  # -> approval node
            if decision.action == "deny":
                self._finish_call(ctx, call, decision.outcome)
                continue
            if decision.action == "rejected":
                self._finish_call(ctx, call, decision.outcome)
                skipped = len(ctx.pending_calls)
                ctx.pending_calls = []
                ctx.final_answer = self.prompt.rejection_summary(
                    call.name,
                    decision.approval["decided_by"],
                    decision.approval["reason"],
                    self._writes(ctx),
                    skipped,
                )
                StateMachine.transition(ctx, ExecutionStatus.REJECTED)
                return
            if decision.tool.definition.access == "read" and (repeated := self._repeated(ctx, call)):
                self._finish_call(ctx, call, repeated)
                continue
            ctx.tool_call_count += 1
            self.tracer.record(ctx, "tool_call", tool=call.name, call_id=call.id, arguments=call.arguments)
            outcome = await self.executor.execute(
                decision.tool,
                decision.args,
                ToolContext(execution_id=ctx.id, call_key=ctx.call_key(call)),
                deadline,
                on_retry=lambda p, call_id=call.id: self.tracer.record(
                    ctx, "tool_retry", call_id=call_id, **p
                ),
            )
            self._finish_call(ctx, call, outcome)

    def _repeated(self, ctx: ExecutionContext, call: ToolCall) -> ToolOutcome | None:
        """Count an identical read call; refuse it once it has already run the allowed number of times."""
        signature = f"{call.name} {json.dumps(call.arguments, sort_keys=True, default=str)}"
        ran = ctx.read_calls.get(signature, 0)
        if ran >= self.settings.max_identical_tool_calls:
            return ToolOutcome.failure(
                "repeated_call",
                f"This exact call already ran {ran} times. Use the earlier result or give your final answer.",
            )
        ctx.read_calls[signature] = ran + 1
        return None

    def _finish_call(self, ctx: ExecutionContext, call: ToolCall, outcome: ToolOutcome) -> None:
        self.tracer.record(
            ctx,
            "tool_result",
            tool=call.name,
            call_id=call.id,
            ok=outcome.ok,
            error_type=outcome.error_type,
            error=outcome.error,
            attempts=outcome.attempts,
            latency_ms=outcome.latency_ms,
            replayed=outcome.replayed,
            output=outcome.output,
        )
        ctx.messages.append(
            Message(
                role="tool",
                tool_call_id=call.id,
                name=call.name,
                content=outcome.to_llm_content(),
                is_error=not outcome.ok,
            )
        )
        ctx.pending_calls.pop(0)
        self.executions.save(ctx)

    # ------------------------------------------------------------------ approval: human in the loop
    async def _approval_step(self, ctx: ExecutionContext, deadline: Deadline) -> None:
        call = ctx.pending_calls[0]
        approval, created = self.approvals.request(ctx, call)  # the node re-runs on resume: never twice
        if created:
            self.tracer.record(
                ctx,
                "approval_requested",
                approval_id=approval["id"],
                tool=call.name,
                arguments=call.arguments,
                expires_at=approval["expires_at"],
            )
        if approval["status"] == "pending":
            StateMachine.transition(ctx, ExecutionStatus.WAITING_APPROVAL)
            ctx.pending_approval_id = approval["id"]
            self.executions.save(ctx)
            interrupt({"approval_id": approval["id"], "tool": call.name, "arguments": call.arguments})
        ctx.pending_approval_id = None  # decided: the tools node applies the decision
