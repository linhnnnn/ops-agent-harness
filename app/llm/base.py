"""BaseLLMProvider: the one interface the agent harness depends on (Adapter pattern)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from app.schemas.llm import LLMResponse, Message


class BaseLLMProvider(ABC):
    provider: str
    model: str

    @abstractmethod
    async def complete(
        self, system: str, messages: list[Message], tools: list[dict[str, Any]]
    ) -> LLMResponse:
        """One model turn. ``tools`` are provider-neutral specs {name, description, parameters}.

        Raises LLMTransientError (retryable), LLMPermanentError or MalformedLLMResponse.
        """
