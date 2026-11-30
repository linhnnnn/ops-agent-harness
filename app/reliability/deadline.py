"""Deadline: the execution's global time budget, applied to every LLM and tool call (not just checked between
loop iterations)."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable
from typing import TypeVar

from app.core.exceptions import ExecutionTimeout

T = TypeVar("T")


class Deadline:
    def __init__(self, seconds: float):
        self._start = time.monotonic()
        self._end = self._start + seconds

    def remaining(self) -> float:
        return self._end - time.monotonic()

    def elapsed(self) -> float:
        return time.monotonic() - self._start

    @property
    def expired(self) -> bool:
        return self.remaining() <= 0

    async def run(self, awaitable: Awaitable[T], timeout: float, what: str) -> T:
        """Await with min(timeout, remaining). Raises TimeoutError when the call's own timeout fires and
        ExecutionTimeout when the execution deadline does."""
        remaining = self.remaining()
        if remaining <= 0:
            if asyncio.iscoroutine(awaitable):
                awaitable.close()  # never started; avoid a "never awaited" warning
            raise ExecutionTimeout(f"execution deadline reached before {what}")
        bounded = min(timeout, remaining)
        try:
            return await asyncio.wait_for(awaitable, bounded)
        except TimeoutError:
            if bounded < timeout:
                raise ExecutionTimeout(f"execution deadline reached during {what}") from None
            raise
