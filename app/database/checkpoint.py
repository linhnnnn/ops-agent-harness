"""LangGraph checkpointer: durable graph state in `<db>.checkpoints.db`, so paused executions survive restarts.

A separate file avoids SQLite write-lock contention with the SQLAlchemy connection."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from pathlib import Path

import aiosqlite
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver


async def open_checkpointer(db_path: str) -> tuple[AsyncSqliteSaver, Callable[[], Awaitable[None]]]:
    conn = await aiosqlite.connect(str(Path(db_path).with_suffix(".checkpoints.db")))
    saver = AsyncSqliteSaver(conn)
    await saver.setup()
    return saver, conn.close
