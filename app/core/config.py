"""Settings, loaded from environment variables or a .env file. Secrets are SecretStr so they never reach logs."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_MODELS = {
    "mock": "mock-ops-v1",  # deterministic rule-based provider: runs without any API key or model server
    "local": "qwen/qwen3-8b",  # model id served by LM Studio (Ollama: e.g. "qwen3:8b")
    "google": "gemini-3.5-flash",  # Gemini via Google AI Studio
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", populate_by_name=True)

    # LLM
    llm_provider: Literal["mock", "local", "google"] = "mock"
    llm_model: str = ""  # empty -> DEFAULT_MODELS[llm_provider]
    llm_temperature: float | None = 0.0
    llm_max_tokens: int = 2048
    llm_timeout_seconds: float = 60.0
    llm_max_retries: int = 2
    local_llm_base_url: str = "http://localhost:1234/v1"  # LM Studio; Ollama: http://localhost:11434/v1
    local_llm_api_key: SecretStr = SecretStr("local")
    google_api_key: SecretStr | None = Field(
        None, validation_alias=AliasChoices("GEMINI_API_KEY", "GOOGLE_API_KEY")
    )

    # Execution limits
    max_agent_steps: int = 10  # LLM decisions per execution
    max_tool_calls: int = 20  # tool calls per execution, including refused ones
    max_identical_tool_calls: int = 2  # times the same read call may run before it is refused
    max_execution_seconds: float = 180.0  # active-time deadline, enforced on LLM and tool calls
    max_repair_attempts: int = 2  # re-prompts after a malformed LLM response
    max_total_tokens: int = 60_000  # input + output tokens per execution
    max_context_chars: int = 24_000  # above this, older tool results are shortened in what the LLM is sent

    # Crash recovery: how often the API looks for interrupted executions (0 = never; `agent recover` still works)
    recovery_interval_seconds: float = 30.0

    # Tool policies (per tool). Access, approval, validation and idempotency are fixed in each ToolDefinition
    # so that safety cannot be switched off by configuration.
    search_kb_timeout_seconds: float = 5.0
    search_kb_max_retries: int = 2
    service_status_timeout_seconds: float = 5.0
    service_status_max_retries: int = 2
    create_incident_timeout_seconds: float = 10.0
    create_incident_max_retries: int = 0  # write tool: no automatic retries
    tool_retry_base_delay_seconds: float = 0.2

    # Approval
    approval_expiry_seconds: float = 3600.0  # waiting for a human does not count towards the deadline

    # Storage and logging
    data_dir: str = "data"
    db_path: str = "opsagent.db"  # executions, steps, approvals, incidents (+ <name>.checkpoints.db)
    log_level: str = "INFO"

    @property
    def model_name(self) -> str:
        return self.llm_model or DEFAULT_MODELS[self.llm_provider]


@lru_cache
def get_settings() -> Settings:
    return Settings()
