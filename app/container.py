"""Wiring shared by the API and the CLI."""

from __future__ import annotations

from dataclasses import dataclass

from app.agent.runner import AgentRunner
from app.core.config import Settings
from app.core.logging import setup_logging
from app.database.repositories import Database
from app.llm.base import BaseLLMProvider
from app.llm.factory import create_llm_provider
from app.tools import build_registry
from app.tools.registry import ToolRegistry


@dataclass
class Container:
    settings: Settings
    db: Database
    registry: ToolRegistry
    runner: AgentRunner


def build_container(settings: Settings, llm: BaseLLMProvider | None = None) -> Container:
    setup_logging(settings.log_level)
    db = Database(settings.db_path)
    registry = build_registry(settings, db)
    runner = AgentRunner(llm or create_llm_provider(settings), registry, db, settings)
    return Container(settings, db, registry, runner)
