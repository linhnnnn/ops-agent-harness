"""Choose the provider from LLM_PROVIDER: mock (default, no key needed), local, google."""

from __future__ import annotations

from app.core.config import Settings
from app.llm.base import BaseLLMProvider


def create_llm_provider(settings: Settings) -> BaseLLMProvider:
    if settings.llm_provider == "mock":
        from app.llm.mock import MockLLMProvider

        return MockLLMProvider(settings.model_name)
    if settings.llm_provider == "local":
        from app.llm.langchain_provider import LocalLLMProvider

        return LocalLLMProvider(settings)
    if settings.llm_provider == "google":
        from app.llm.langchain_provider import GeminiProvider

        return GeminiProvider(settings)
    raise ValueError(f"unknown LLM_PROVIDER {settings.llm_provider!r}")
