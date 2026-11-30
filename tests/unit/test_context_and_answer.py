"""Context window, token budget and the check of the final answer."""

from __future__ import annotations

import pytest
from conftest import events
from fixtures.fake_llm import final, tool_call

from app.agent.context_window import ContextWindow
from app.agent.state_machine import ExecutionStatus
from app.safety.answer_check import check_answer
from app.schemas.llm import LLMResponse, Message

INCIDENT = dict(
    title="orders-db degraded", description="error rate 3.1 percent, replica lag", severity="SEV2"
)


def history(n, size=1000):
    out = [Message(role="user", content="objective")]
    for i in range(n):
        out.append(Message(role="assistant", content=""))
        out.append(
            Message(role="tool", tool_call_id=f"c{i}", name="search_knowledge_base", content=str(i) * size)
        )
    return out


def test_old_tool_results_are_shortened_only_when_the_history_is_too_long():
    small = history(3)
    assert ContextWindow(max_chars=10_000).view(small) == (small, 0)
    view, shortened = ContextWindow(max_chars=2_500).view(history(5))
    assert shortened == 3 and view[0].content == "objective"
    results = [m for m in view if m.role == "tool"]
    assert [len(m.content) == 1000 for m in results] == [False, False, False, True, True]
    assert all("shortened by the harness" in m.content for m in results[:3])
    assert [m.tool_call_id for m in results] == ["c0", "c1", "c2", "c3", "c4"]


def test_shortening_does_not_change_the_stored_history():
    messages = history(5)
    ContextWindow(max_chars=100).view(messages)
    assert all(len(m.content) == 1000 for m in messages if m.role == "tool")


async def test_the_model_gets_the_shortened_view_and_the_trace_says_so(make_runner, db):
    searches = [tool_call("search_knowledge_base", query=f"runbook {i}") for i in range(4)]
    runner, llm = make_runner([*searches, final("done")], max_context_chars=2_000)
    state = await runner.start("read runbooks")
    assert any("shortened by the harness" in m.content for m in llm.calls[-1])
    assert not any("shortened by the harness" in m.content for m in state.messages)
    assert events(db, state.id, "context_compacted")


async def test_token_budget_stops_the_run(make_runner):
    costly = LLMResponse(
        tool_calls=tool_call("get_service_status", service_name="orders-db").tool_calls, input_tokens=600
    )
    runner, llm = make_runner([costly, final("never reached")], max_total_tokens=500)
    state = await runner.start("check")
    assert state.status == ExecutionStatus.LIMIT_REACHED and state.error.startswith("max_total_tokens")
    assert len(llm.calls) == 1


@pytest.mark.parametrize(
    "answer",
    [
        "The incident has been created.",
        "I have created an incident for orders-db.",
        "I opened incident INC-9999 for this.",
        "See INC-4242 for details.",
    ],
)
def test_claims_without_evidence_are_detected(answer):
    assert check_answer(answer, "check orders-db", [], wrote=False)


@pytest.mark.parametrize(
    "answer",
    [
        "orders-db is degraded. No incident has been created.",
        "I have not created an incident because the service is healthy.",
        "The proposal needs approval before an incident can be created.",
        "A similar problem is described in INC-1014.",
    ],
)
def test_honest_answers_pass(answer):
    evidence = [Message(role="tool", name="search_knowledge_base", content="Postmortem INC-1014 ...")]
    assert check_answer(answer, "check orders-db", evidence, wrote=False) is None


async def test_a_false_claim_is_sent_back_once_and_then_corrected(make_runner, db):
    lie = final("I have created an incident INC-7777 for orders-db.")
    runner, llm = make_runner([lie, final("No incident was created.")])
    state = await runner.start("check orders-db")
    assert state.status == ExecutionStatus.COMPLETED and state.final_answer == "No incident was created."
    assert "INC-7777" in llm.calls[1][-1].content  # the model was told what was wrong
    assert events(db, state.id, "answer_check_failed")


async def test_a_repeated_false_claim_is_delivered_with_a_correction(make_runner, db):
    lie = final("The incident has been created.")
    runner, _ = make_runner([lie, lie])
    state = await runner.start("check orders-db")
    assert state.status == ExecutionStatus.COMPLETED and db.incidents.list() == []
    assert "[harness check]" in state.final_answer and "no incident was created" in state.final_answer.lower()


async def test_a_true_claim_after_an_approved_write_passes(make_runner, db):
    runner, _ = make_runner(
        [tool_call("create_incident", **INCIDENT), final("The incident has been created: INC-2001.")]
    )
    state = await runner.start("open an incident")
    state = await runner.resolve(state.id, state.pending_approval_id, True, "alex")
    assert state.final_answer == "The incident has been created: INC-2001."
    assert not events(db, state.id, "answer_check_failed")
