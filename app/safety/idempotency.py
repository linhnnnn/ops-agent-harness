"""IdempotencyManager: a write tool call runs at most once per call key; repeats return the first result.

Protects against duplicate incidents when a call is executed again, e.g. a graph node re-run on resume after a
crash. Limitation: the tool's write and the idempotency record are separate transactions (see docs).
"""

from __future__ import annotations

from typing import Any

from app.database.repositories import IdempotencyRepository


class IdempotencyManager:
    def __init__(self, records: IdempotencyRepository):
        self.records = records

    def lookup(self, key: str) -> dict[str, Any] | None:
        return self.records.get(key)

    def record(self, key: str, tool_name: str, result: dict[str, Any]) -> None:
        self.records.save(key, tool_name, result)
