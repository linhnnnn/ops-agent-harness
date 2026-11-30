"""Agent loop: tool execution, final answers, execution history and trace."""

from conftest import content, events, tool_messages, tool_results
from fixtures.fake_llm import final, tool_call

from app.agent.state_machine import ExecutionStatus
from app.schemas.llm import LLMResponse, ToolCall


async def test_single_tool_execution(make_runner, db):
    runner, llm = make_runner(
        [tool_call("get_service_status", service_name="payments-api"), final("payments-api is healthy.")]
    )
    state = await runner.start("Is payments-api ok?")

    assert state.status == ExecutionStatus.COMPLETED and state.final_answer == "payments-api is healthy."
    assert content(tool_messages(state)[0])["status"] == "HEALTHY"
    assert [m.role for m in llm.calls[1]] == ["user", "assistant", "tool"]  # the LLM saw the tool result


async def test_multiple_tool_execution_with_history_and_trace(make_runner, db):
    runner, _ = make_runner(
        [
            tool_call("search_knowledge_base", query="orders-db replica lag runbook"),
            tool_call("get_service_status", service_name="orders-db"),
            final("orders-db is degraded because of replica lag."),
        ]
    )
    state = await runner.start("Why is orders-db slow?")

    assert state.status == ExecutionStatus.COMPLETED
    assert state.step == 3 and state.tool_call_count == 2
    assert [m.role for m in state.messages] == ["user", "assistant", "tool", "assistant", "tool", "assistant"]
    assert content(tool_messages(state)[0])["documents"]

    stored = db.executions.get(state.id)  # state and history are persisted
    assert stored.status == ExecutionStatus.COMPLETED and len(stored.messages) == 6

    types = [e["type"] for e in events(db, state.id)]
    assert types[0] == "execution_created" and types[-1] == "execution_finished"
    assert types.count("llm_decision") == 3 and types.count("tool_result") == 2
    assert all(r["ok"] for r in tool_results(db, state.id))


async def test_several_tool_calls_in_one_turn(make_runner):
    runner, _ = make_runner(
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(id="a", name="get_service_status", arguments={"service_name": "orders-db"}),
                    ToolCall(id="b", name="get_service_status", arguments={"service_name": "cdn-edge"}),
                ]
            ),
            final("done"),
        ]
    )
    state = await runner.start("check orders-db and cdn-edge")
    assert state.status == ExecutionStatus.COMPLETED
    assert [m.tool_call_id for m in tool_messages(state)] == ["a", "b"]


async def test_final_answer_without_tools(make_runner):
    runner, _ = make_runner([final("Hello! Ask me about a service.")])
    state = await runner.start("hi")
    assert state.status == ExecutionStatus.COMPLETED and state.tool_call_count == 0 and state.step == 1


async def test_token_usage_is_tracked(make_runner, db):
    runner, _ = make_runner(
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(id="a", name="get_service_status", arguments={"service_name": "orders-db"})
                ],
                input_tokens=100,
                output_tokens=10,
            ),
            LLMResponse(content="done", input_tokens=150, output_tokens=20),
        ]
    )
    state = await runner.start("check orders-db")
    assert (state.input_tokens, state.output_tokens) == (250, 30)
    [summary] = events(db, state.id, "execution_finished")
    assert summary["payload"]["input_tokens"] == 250
