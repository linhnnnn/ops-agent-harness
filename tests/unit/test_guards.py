"""Guards found in review: complete knowledge-base text, truthful rejection and stop messages, harness-owned call
keys, per-run tool-call cap, repeated-call refusal, truncated answers and unknown tool arguments."""

from __future__ import annotations

import json

from conftest import DATA_DIR, content, events, tool_messages, tool_results
from fixtures.fake_llm import final, tool_call

from app.agent.state_machine import ExecutionStatus
from app.schemas.llm import LLMResponse, ToolCall
from app.tools.base import ToolContext
from app.tools.data import load_jsonl

FIRST = dict(title="orders-db degraded", description="error rate 3.1 percent, replica lag", severity="SEV2")
SECOND = dict(title="orders-db replica lag", description="second incident, replica lag 40s", severity="SEV3")


async def test_knowledge_base_returns_whole_articles(settings, db):
    from app.tools import build_registry

    tool = build_registry(settings, db).get("search_knowledge_base")
    args = tool.definition.input_schema(query="incident severity policy", top_k=1)
    [doc] = (await tool.run(args, ToolContext("exec_1", "exec_1:c1"))).documents
    articles = {a["id"]: a["content"] for a in load_jsonl(DATA_DIR / "knowledge_base.jsonl")}
    assert doc.id == "KB-001" and doc.snippet == articles["KB-001"]
    assert all(level in doc.snippet for level in ("SEV1", "SEV2", "SEV3", "SEV4"))


async def test_rejection_after_a_write_reports_what_already_happened(make_runner, db):
    two = LLMResponse(
        tool_calls=[
            ToolCall(id="w1", name="create_incident", arguments=FIRST),
            ToolCall(id="w2", name="create_incident", arguments=SECOND),
        ]
    )
    runner, _ = make_runner([two])
    state = await runner.start("open incidents")
    state = await runner.resolve(state.id, state.pending_approval_id, True, "alex")
    state = await runner.resolve(state.id, state.pending_approval_id, False, "alex", "duplicate")

    assert state.status == ExecutionStatus.REJECTED
    [incident] = db.incidents.list()
    assert "No action was taken" not in state.final_answer
    assert incident["incident_id"] in state.final_answer and "was not run" in state.final_answer


async def test_a_reused_call_id_still_asks_for_its_own_approval(make_runner, db):
    runner, _ = make_runner(
        [
            tool_call("create_incident", call_id="call_0", **FIRST),
            tool_call("create_incident", call_id="call_0", **SECOND),
            final("done"),
        ]
    )
    state = await runner.start("open incidents")
    first = state.pending_approval_id
    state = await runner.resolve(state.id, first, True, "alex")
    assert state.status == ExecutionStatus.WAITING_APPROVAL and state.pending_approval_id != first
    state = await runner.resolve(state.id, state.pending_approval_id, True, "alex")
    assert state.status == ExecutionStatus.COMPLETED and len(db.incidents.list()) == 2


async def test_tool_calls_are_capped_per_execution(make_runner, db):
    flood = LLMResponse(
        tool_calls=[
            ToolCall(id=f"c{i}", name="search_knowledge_base", arguments={"query": f"policy {i}"})
            for i in range(50)
        ]
    )
    runner, _ = make_runner([flood], max_tool_calls=5)
    state = await runner.start("search a lot")
    assert state.status == ExecutionStatus.LIMIT_REACHED and state.error.startswith("max_tool_calls")
    assert len(tool_results(db, state.id)) == 5
    assert "Stopped before finishing" in state.final_answer


async def test_the_same_read_call_is_refused_after_two_runs(make_runner, db):
    same = tool_call("search_knowledge_base", query="severity policy")
    runner, _ = make_runner([same, same, same, final("ok")])
    state = await runner.start("search")
    assert [r["error_type"] for r in tool_results(db, state.id)] == [None, None, "repeated_call"]
    assert content(tool_messages(state)[-1])["error"] == "repeated_call"
    assert state.status == ExecutionStatus.COMPLETED


async def test_step_limit_tells_the_user_what_was_done(make_runner):
    runner, _ = make_runner(
        default=tool_call("get_service_status", service_name="orders-db"), max_agent_steps=2
    )
    state = await runner.start("loop")
    assert state.status == ExecutionStatus.LIMIT_REACHED
    assert "Stopped before finishing" in state.final_answer and "get_service_status" in state.final_answer


async def test_truncated_answer_is_not_a_final_answer(make_runner, db):
    cut = LLMResponse(content="The service is", stop_reason="length")
    cut_gemini = LLMResponse(content="The service", stop_reason="MAX_TOKENS")
    runner, _ = make_runner([cut, cut_gemini, final("The service is healthy.")])
    state = await runner.start("check")
    assert state.status == ExecutionStatus.COMPLETED and state.final_answer == "The service is healthy."
    assert [e["payload"]["reason"] for e in events(db, state.id, "llm_malformed")] == [
        "the response was cut off"
    ] * 2


async def test_unknown_arguments_never_reach_a_human(make_runner, db):
    runner, _ = make_runner([tool_call("create_incident", **FIRST, assignee="someone"), final("ok")])
    state = await runner.start("open an incident")
    assert state.status == ExecutionStatus.COMPLETED and db.approvals.list(state.id) == []
    assert content(tool_messages(state)[0])["error"] == "invalid_arguments"


def test_llm_tool_spec_does_not_change_with_strict_inputs(settings, db):
    from app.tools import build_registry

    assert "additionalProperties" not in json.dumps(build_registry(settings, db).llm_specs())
