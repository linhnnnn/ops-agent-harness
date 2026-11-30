"""Crash recovery: a run whose process died is continued from its checkpoint, writes happen once."""

from __future__ import annotations

import pytest
from conftest import events
from fixtures.fake_llm import ScriptedLLM, final, tool_call

from app.agent.runner import AgentRunner
from app.agent.state_machine import ExecutionStatus
from app.tools import build_registry

INCIDENT = dict(
    title="orders-db degraded", description="error rate 3.1 percent, replica lag", severity="SEV2"
)


class Crash(BaseException):
    """Stands for a killed process: not an Exception, so the harness cannot turn it into a FAILED run."""


@pytest.fixture
async def restart(settings, db):
    """A new runner on the same database: what a restarted process sees."""
    runners = []

    def _make(script):
        runner = AgentRunner(ScriptedLLM(script), build_registry(settings, db), db, settings)
        runners.append(runner)
        return runner

    yield _make
    for r in runners:
        await r.aclose()


def only_id(db):
    [row] = db.executions.interrupted(older_than_seconds=0)
    return row


async def test_crash_during_an_llm_call_is_continued(restart, db):
    first = restart([tool_call("get_service_status", service_name="orders-db"), Crash()])
    with pytest.raises(Crash):
        await first.start("check orders-db")
    run_id = only_id(db)
    assert db.executions.get(run_id) is not None

    state = await restart([final("orders-db is degraded.")]).recover(run_id, stale_seconds=0)
    assert state.status == ExecutionStatus.COMPLETED and state.final_answer == "orders-db is degraded."
    assert state.tool_call_count == 1  # the tool that already ran is not run again
    assert events(db, run_id, "execution_recovered")


async def test_crash_right_after_the_write_creates_one_incident(restart, db):
    first = restart([tool_call("create_incident", call_id="inc1", **INCIDENT)])
    waiting = await first.start("open an incident")
    first.loop.executor.idempotency.record = lambda *a, **k: (_ for _ in ()).throw(Crash())
    with pytest.raises(Crash):
        await first.resolve(waiting.id, waiting.pending_approval_id, True, "alex")
    assert len(db.incidents.list()) == 1

    state = await restart([final("Created.")]).recover(waiting.id, stale_seconds=0)
    assert state.status == ExecutionStatus.COMPLETED and len(db.incidents.list()) == 1


async def test_crash_between_the_decision_and_the_resume_is_continued(restart, db):
    first = restart([tool_call("create_incident", call_id="inc1", **INCIDENT)])
    waiting = await first.start("open an incident")

    def die(_):
        raise Crash()

    original, db.executions.claim_for_resume = db.executions.claim_for_resume, die
    with pytest.raises(Crash):
        await first.resolve(waiting.id, waiting.pending_approval_id, True, "alex")
    db.executions.claim_for_resume = original
    assert db.incidents.list() == []

    state = await restart([final("Created.")]).recover(waiting.id, stale_seconds=0)
    assert state.status == ExecutionStatus.COMPLETED and len(db.incidents.list()) == 1


async def test_recovery_leaves_live_and_waiting_runs_alone(restart, db):
    runner = restart([tool_call("create_incident", **INCIDENT)])
    waiting = await runner.start("open an incident")
    assert db.executions.interrupted(older_than_seconds=0) == []  # a human has not decided yet
    assert await runner.recover_interrupted(stale_seconds=0) == []

    crashing = restart([Crash()])
    with pytest.raises(Crash):
        await crashing.start("check something")
    assert await runner.recover_interrupted(stale_seconds=3600) == []  # too recent: it may still be running
    assert db.executions.get(waiting.id).status == ExecutionStatus.WAITING_APPROVAL


async def test_a_run_that_keeps_crashing_is_failed(restart, db):
    with pytest.raises(Crash):
        await restart([Crash()]).start("check something")
    run_id = only_id(db)
    for _ in range(3):
        with pytest.raises(Crash):
            await restart([Crash()]).recover(run_id, stale_seconds=0)
    state = await restart([]).recover(run_id, stale_seconds=0)
    assert state.status == ExecutionStatus.FAILED and "recovery" in state.error
