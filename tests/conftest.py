from __future__ import annotations

import json
from pathlib import Path

import pytest
from fixtures.fake_llm import ScriptedLLM

from app.agent.runner import AgentRunner
from app.core.config import Settings
from app.database.repositories import Database
from app.tools import build_registry

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        _env_file=None,
        db_path=str(tmp_path / "test.db"),
        data_dir=str(DATA_DIR),
        service_status_timeout_seconds=0.3,
        service_status_max_retries=2,
        tool_retry_base_delay_seconds=0.001,
        llm_max_retries=2,
        llm_timeout_seconds=5,
        max_agent_steps=10,
        max_execution_seconds=30,
        log_level="WARNING",
    )


@pytest.fixture
def db(settings) -> Database:
    return Database(settings.db_path)


@pytest.fixture
async def make_runner(settings, db):
    """Build a runner with a ScriptedLLM and the real tools; settings can be overridden per test."""
    runners: list[AgentRunner] = []

    def _make(script=None, default=None, delay_s=0.0, **overrides) -> tuple[AgentRunner, ScriptedLLM]:
        s = settings.model_copy(update=overrides)
        llm = ScriptedLLM(script, default=default, delay_s=delay_s)
        runner = AgentRunner(llm, build_registry(s, db), db, s)
        runners.append(runner)
        return runner, llm

    yield _make
    for r in runners:
        await r.aclose()


def tool_messages(ctx):
    return [m for m in ctx.messages if m.role == "tool"]


def events(db, execution_id, type_=None):
    return [e for e in db.steps.list(execution_id) if type_ is None or e["type"] == type_]


def tool_results(db, execution_id):
    return [e["payload"] for e in events(db, execution_id, "tool_result")]


def content(msg) -> dict:
    return json.loads(msg.content)
