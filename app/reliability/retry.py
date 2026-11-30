"""Retry policy (Tenacity): bounded attempts, exponential backoff with jitter, never sleeping past the deadline."""

from __future__ import annotations

from collections.abc import Callable

from tenacity import (
    AsyncRetrying,
    RetryCallState,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from app.reliability.deadline import Deadline

OnRetry = Callable[[int, BaseException, float], None]  # (attempt, error, sleep_seconds)


def retrying(
    max_attempts: int,
    retry_on: tuple[type[BaseException], ...],
    deadline: Deadline,
    base_delay: float,
    max_delay: float,
    on_retry: OnRetry | None = None,
) -> AsyncRetrying:
    # delay = base * 2^(attempt-1) + U(0, base): Tenacity's default jitter of 1 s would swamp a small base delay
    backoff = wait_exponential_jitter(multiplier=base_delay, max=max_delay, jitter=base_delay)

    def wait(rs: RetryCallState) -> float:
        return max(0.0, min(backoff(rs), deadline.remaining()))

    def before_sleep(rs: RetryCallState) -> None:
        if on_retry:
            on_retry(rs.attempt_number, rs.outcome.exception(), rs.next_action.sleep)

    return AsyncRetrying(
        stop=stop_after_attempt(max_attempts),
        wait=wait,
        before_sleep=before_sleep,
        retry=retry_if_exception_type(retry_on),
        reraise=True,
    )
