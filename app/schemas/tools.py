"""Input/output schemas of the three tools. Input schemas are also what the LLM sees."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Severity = Literal["SEV1", "SEV2", "SEV3", "SEV4"]


class ToolInput(BaseModel):
    """Unknown arguments are an error: a human must never approve a field that would be silently dropped."""

    model_config = ConfigDict(extra="forbid")


# ---- search_knowledge_base
class SearchKnowledgeBaseInput(ToolInput):
    query: str = Field(min_length=2, max_length=500, description="Free-text search query")
    top_k: int = Field(3, ge=1, le=10, description="Number of documents to return")


class KBDocument(BaseModel):
    id: str
    title: str
    service: str | None
    snippet: str
    score: float = Field(ge=0)


class SearchKnowledgeBaseOutput(BaseModel):
    documents: list[KBDocument]


# ---- get_service_status
class ServiceStatusInput(ToolInput):
    service_name: str = Field(
        pattern=r"^[a-z0-9][a-z0-9-]{1,49}$", description="Service name, e.g. payments-api"
    )

    @field_validator("service_name", mode="before")
    @classmethod
    def _normalize(cls, v: Any) -> Any:
        return v.strip().lower() if isinstance(v, str) else v


class ServiceStatusOutput(BaseModel):
    service_name: str
    status: Literal["HEALTHY", "DEGRADED", "DOWN"]
    latency_ms: float = Field(ge=0)
    error_rate: float = Field(ge=0, le=1)
    checked_at: str
    tier: str
    owner_team: str
    notes: str | None = None


# ---- create_incident
class CreateIncidentInput(ToolInput):
    title: str = Field(min_length=5, max_length=120, description="Short, specific title")
    description: str = Field(
        min_length=10, max_length=4000, description="Impact, evidence and suspected cause"
    )
    severity: Severity = Field(
        description="SEV1 (critical outage) .. SEV4 (low impact), per the severity policy"
    )


class CreateIncidentOutput(BaseModel):
    incident_id: str = Field(pattern=r"^INC-\d+$")
    status: Literal["open"]
    title: str
    severity: Severity
