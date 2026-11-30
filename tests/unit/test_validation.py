"""Validation of tool inputs/outputs, the tool allowlist and malformed LLM responses."""

from conftest import content, events, tool_messages, tool_results
from fixtures.fake_llm import final, tool_call

from app.agent.state_machine import ExecutionStatus
from app.core.exceptions import MalformedLLMResponse
from app.schemas.llm import LLMResponse, ToolCall


async def test_invalid_input_goes_back_to_llm_which_corrects(make_runner):
    runner, _ = make_runner(
        [
            tool_call("get_service_status", service_name="Not A Valid Name!!"),
            tool_call("get_service_status", service_name="orders-db"),
            final("orders-db is degraded"),
        ]
    )
    state = await runner.start("check orders db")
    first, second = tool_messages(state)
    assert first.is_error and content(first)["error"] == "invalid_arguments"
    assert not second.is_error and state.status == ExecutionStatus.COMPLETED


async def test_invalid_output_is_not_a_success(make_runner, db):
    runner, _ = make_runner(
        [tool_call("get_service_status", service_name="broken-metrics"), final("bad data")]
    )
    state = await runner.start("check broken-metrics")
    [result] = tool_results(db, state.id)
    assert not result["ok"] and result["error_type"] == "invalid_output" and result["output"] is None


async def test_unknown_tool_is_rejected(make_runner):
    runner, _ = make_runner([tool_call("delete_database", target="prod"), final("cannot do that")])
    state = await runner.start("drop the prod database")
    msg = tool_messages(state)[0]
    assert msg.is_error and content(msg)["error"] == "unknown_tool"


async def test_malformed_json_arguments(make_runner):
    bad = LLMResponse(
        tool_calls=[
            ToolCall(
                id="c1",
                name="get_service_status",
                raw_arguments='{"service_name": ',
                parse_error="Expecting value",
            )
        ]
    )
    runner, _ = make_runner([bad, tool_call("get_service_status", service_name="orders-db"), final("ok")])
    state = await runner.start("check orders-db")
    assert content(tool_messages(state)[0])["error"] == "malformed_arguments"
    assert state.status == ExecutionStatus.COMPLETED


async def test_empty_response_is_repaired(make_runner, db):
    runner, llm = make_runner([LLMResponse(), final("recovered")])
    state = await runner.start("hello")
    assert state.status == ExecutionStatus.COMPLETED and state.repair_attempts == 1
    assert llm.calls[1][-1].content.startswith("[harness]")
    assert events(db, state.id, "llm_malformed")


async def test_unparseable_provider_response_is_repaired(make_runner):
    runner, _ = make_runner([MalformedLLMResponse("expected AIMessage"), final("recovered")])
    state = await runner.start("hello")
    assert state.status == ExecutionStatus.COMPLETED


async def test_repair_is_bounded(make_runner):
    runner, _ = make_runner(default=LLMResponse(), max_repair_attempts=2)
    state = await runner.start("hello")
    assert state.status == ExecutionStatus.FAILED and "repair" in state.error
