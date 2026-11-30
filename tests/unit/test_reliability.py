"""Reliability: tool retries/timeouts, LLM retries, step limit and execution deadline."""

import asyncio
import itertools

from conftest import content, events, tool_messages, tool_results
from fixtures.fake_llm import final, tool_call

from app.agent.state_machine import ExecutionStatus
from app.core.exceptions import LLMPermanentError, LLMTransientError

counter = itertools.count()


def endless_search(_messages):
    return tool_call("search_knowledge_base", query=f"query number {next(counter)}")


async def _no_sleep(*_):
    return None


# ---------------------------------------------------------------- tools
async def test_retry_succeeds(make_runner, db):
    runner, _ = make_runner([tool_call("get_service_status", service_name="flaky-gateway"), final("ok")])
    state = await runner.start("check flaky-gateway")
    [result] = tool_results(db, state.id)
    assert state.status == ExecutionStatus.COMPLETED and result["ok"] and result["attempts"] == 3
    assert len(events(db, state.id, "tool_retry")) == 2


async def test_retry_exhausted_goes_back_to_llm(make_runner, db):
    runner, _ = make_runner(
        [tool_call("get_service_status", service_name="flaky-gateway"), final("gave up")],
        service_status_max_retries=1,
    )
    state = await runner.start("check flaky-gateway")
    [msg] = tool_messages(state)
    assert msg.is_error and content(msg)["error"] == "transient_error"
    assert tool_results(db, state.id)[0]["attempts"] == 2
    assert (
        state.status == ExecutionStatus.COMPLETED
    )  # the execution survives; the LLM decides what to do next


async def test_tool_timeout_is_retried(make_runner, db):
    runner, _ = make_runner(
        [tool_call("get_service_status", service_name="slow-reporting"), final("slow")],
        service_status_timeout_seconds=0.05,
        service_status_max_retries=1,
    )
    state = await runner.start("check slow-reporting")
    [result] = tool_results(db, state.id)
    assert result["error_type"] == "timeout" and result["attempts"] == 2


async def test_permanent_tool_error_is_not_retried(make_runner, db):
    runner, _ = make_runner(
        [tool_call("get_service_status", service_name="loyalty-points-service"), final("?")]
    )
    state = await runner.start("check loyalty-points-service")
    [result] = tool_results(db, state.id)
    assert result["error_type"] == "tool_error" and result["attempts"] == 1 and "not found" in result["error"]


async def test_tool_internal_error_is_controlled(make_runner, db):
    runner, _ = make_runner([tool_call("search_knowledge_base", query="anything"), final("handled")])

    async def boom(args, ctx):
        raise RuntimeError("bug in tool")

    runner.registry.get("search_knowledge_base").run = boom
    state = await runner.start("search")
    assert state.status == ExecutionStatus.COMPLETED
    assert tool_results(db, state.id)[0]["error_type"] == "unexpected_error"


# ---------------------------------------------------------------- LLM
async def test_llm_transient_error_is_retried(make_runner, db, monkeypatch):
    monkeypatch.setattr("asyncio.sleep", _no_sleep)
    runner, _ = make_runner([LLMTransientError("429 rate limit"), LLMTransientError("503"), final("ok")])
    state = await runner.start("hello")
    assert state.status == ExecutionStatus.COMPLETED
    assert len(events(db, state.id, "llm_retry")) == 2


async def test_llm_unavailable_fails_the_execution(make_runner, monkeypatch):
    monkeypatch.setattr("asyncio.sleep", _no_sleep)
    runner, _ = make_runner(default=LLMTransientError("503"))
    state = await runner.start("hello")
    assert state.status == ExecutionStatus.FAILED and "unavailable" in state.error


async def test_llm_permanent_error_fails_fast(make_runner):
    runner, llm = make_runner([LLMPermanentError("401 invalid api key")])
    state = await runner.start("hello")
    assert state.status == ExecutionStatus.FAILED and len(llm.calls) == 1


# ---------------------------------------------------------------- execution limits
async def test_max_steps_reached(make_runner, db):
    runner, llm = make_runner(default=endless_search, max_agent_steps=4)
    state = await runner.start("loop forever")
    assert state.status == ExecutionStatus.LIMIT_REACHED and state.error.startswith("max_agent_steps")
    assert len(llm.calls) == 4
    assert events(db, state.id, "limit_reached")


async def test_deadline_reached(make_runner):
    runner, _ = make_runner(
        default=endless_search, delay_s=0.05, max_execution_seconds=0.2, max_agent_steps=100
    )
    state = await runner.start("slow loop")
    assert state.status == ExecutionStatus.TIMEOUT and state.active_seconds < 1.0


async def test_deadline_applies_during_llm_call(make_runner):
    runner, _ = make_runner([final("never")], delay_s=10, max_execution_seconds=0.2)
    state = await runner.start("hang")
    assert state.status == ExecutionStatus.TIMEOUT and "LLM call" in state.error


async def test_deadline_applies_during_tool_call(make_runner):
    """The tool's own timeout (10s) is longer than the remaining execution time (0.3s)."""
    runner, _ = make_runner(
        [tool_call("get_service_status", service_name="slow-reporting"), final("x")],
        service_status_timeout_seconds=10,
        max_execution_seconds=0.3,
    )
    state = await runner.start("check slow-reporting")
    assert state.status == ExecutionStatus.TIMEOUT and "tool call" in state.error


async def test_waiting_for_approval_is_not_execution_time(make_runner):
    runner, _ = make_runner(
        [
            tool_call(
                "create_incident", title="orders-db degraded", description="replica lag 40s", severity="SEV2"
            ),
            final("done"),
        ],
        max_execution_seconds=0.5,
    )
    state = await runner.start("open an incident")
    await asyncio.sleep(0.6)  # the human takes longer than the whole execution budget
    state = await runner.resolve(state.id, state.pending_approval_id, True)
    assert state.status == ExecutionStatus.COMPLETED
    assert state.approval_wait_seconds >= 0.6 and state.active_seconds < 0.5
