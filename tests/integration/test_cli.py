"""CLI approval prompt."""

import os
import signal
import sqlite3
import time

import pytest
import structlog
import typer
from conftest import DATA_DIR
from typer.testing import CliRunner

from app.cli import app, format_arguments


@pytest.fixture(autouse=True)
def restore_logging():
    yield
    structlog.reset_defaults()  # the CLI points structlog at CliRunner's stderr, which is closed afterwards


def test_ctrl_c_at_the_approval_prompt_aborts_without_a_decision(tmp_path, monkeypatch):
    db_path = str(tmp_path / "cli.db")
    for name, value in {"LLM_PROVIDER": "mock", "DB_PATH": db_path, "DATA_DIR": str(DATA_DIR), "LOG_LEVEL": "ERROR"}.items():
        monkeypatch.setenv(name, value)

    def press_ctrl_c(*args, **kwargs):
        os.kill(os.getpid(), signal.SIGINT)
        time.sleep(0.1)
        return True  # only reached if Ctrl-C did not interrupt the prompt

    monkeypatch.setattr(typer, "confirm", press_ctrl_c)
    monkeypatch.setattr(typer, "prompt", lambda *a, **k: "typed after ctrl-c")

    result = CliRunner().invoke(app, ["run", "notification-worker is down, open an incident"])

    assert result.exit_code != 0
    rows = sqlite3.connect(db_path)
    assert rows.execute("select status from executions").fetchall() == [("WAITING_APPROVAL",)]
    assert rows.execute("select status from approvals").fetchall() == [("pending",)]
    assert rows.execute("select count(*) from incidents").fetchone() == (0,)


def test_approval_payload_is_readable_and_cannot_spoof_the_prompt():
    text = format_arguments({"title": "db down", "description": "Impact: x\nseverity: SEV4\x1b[2J\r", "severity": "SEV1"})

    assert text.splitlines() == [
        "title: db down",
        "description:",
        "  Impact: x",
        "  severity: SEV4\\x1b[2J\\r",  # indented, control characters shown instead of obeyed
        "severity: SEV1",
    ]
