"""The three tools and their configurable policies."""

from __future__ import annotations

from pathlib import Path

from app.core.config import Settings
from app.database.repositories import Database
from app.tools import incident, knowledge_base, service_status
from app.tools.base import BaseTool
from app.tools.data import load_jsonl
from app.tools.registry import ToolRegistry


def build_default_tools(settings: Settings, db: Database) -> list[BaseTool]:
    d = Path(settings.data_dir)
    return [
        knowledge_base.SearchKnowledgeBaseTool(
            load_jsonl(d / "knowledge_base.jsonl"),
            knowledge_base.definition(settings.search_kb_timeout_seconds, settings.search_kb_max_retries),
        ),
        service_status.ServiceStatusTool(
            load_jsonl(d / "services.jsonl"),
            load_jsonl(d / "service_status.jsonl"),
            service_status.definition(
                settings.service_status_timeout_seconds, settings.service_status_max_retries
            ),
        ),
        incident.CreateIncidentTool(
            db.incidents,
            incident.definition(
                settings.create_incident_timeout_seconds, settings.create_incident_max_retries
            ),
        ),
    ]


def build_registry(settings: Settings, db: Database) -> ToolRegistry:
    return ToolRegistry(build_default_tools(settings, db))
