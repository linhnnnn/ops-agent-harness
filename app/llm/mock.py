"""MockLLMProvider: a deterministic, rule-based stand-in for an LLM (LLM_PROVIDER=mock, the default).

It lets graders run the whole project without an API key or model server. It speaks the same protocol as a
real model (tool calls, then a final answer) but decides with simple rules:
    search the KB -> check the service named in the objective -> if the objective asks for an incident and the
    service is DEGRADED/DOWN, propose one with the severity from the policy matrix -> summarize.
For demos and tests only; it says nothing about real model quality.
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Any

from app.llm.base import BaseLLMProvider
from app.schemas.llm import LLMResponse, Message, ToolCall

_SERVICE = re.compile(r"\b[a-z0-9]+(?:-[a-z0-9]+)+\b")  # e.g. orders-db, payments-api
_WANTS_INCIDENT = re.compile(r"incident|escalate|page|sev[1-4]?", re.I)


def severity_for(status: dict[str, Any]) -> str:
    """The tier x status matrix from the incident severity policy (KB-001)."""
    tier, state = status.get("tier"), status["status"]
    if tier == "critical":
        return "SEV1" if state == "DOWN" else "SEV2"
    if tier == "high":
        return "SEV2" if state == "DOWN" or status["error_rate"] >= 0.02 else "SEV3"
    return "SEV3" if tier == "medium" else "SEV4"


def _evidence(status: dict[str, Any]) -> str:
    return (
        f"error rate {status['error_rate'] * 100:g}%, latency {status['latency_ms']:g} ms "
        f"(checked {status['checked_at']})"
    )


def _ticket(status: dict[str, Any]) -> str:
    return "\n".join(
        [
            f"Impact: {status['service_name']} ({status['tier']} tier, owner: {status['owner_team']}) "
            f"is {status['status']}.",
            f"Evidence: {_evidence(status)}.",
            f"Suspected cause (monitoring notes): {status.get('notes') or 'unknown'}",
        ]
    )


def _call(name: str, **args: Any) -> LLMResponse:
    return LLMResponse(tool_calls=[ToolCall(id=f"call_{uuid.uuid4().hex[:10]}", name=name, arguments=args)])


class MockLLMProvider(BaseLLMProvider):
    provider = "mock"

    def __init__(self, model: str = "mock-ops-v1"):
        self.model = model

    async def complete(
        self, system: str, messages: list[Message], tools: list[dict[str, Any]]
    ) -> LLMResponse:
        resp = self._decide(messages)
        resp.input_tokens = (len(system) + sum(len(m.content) for m in messages)) // 4  # rough estimate
        resp.output_tokens = max(1, len(resp.content) // 4 + 10 * len(resp.tool_calls))
        return resp

    def _decide(self, messages: list[Message]) -> LLMResponse:
        objective = messages[0].content
        results = {m.name: m for m in messages if m.role == "tool"}
        match = _SERVICE.search(objective.lower())
        service = match.group(0) if match else None

        if "search_knowledge_base" not in results:
            return _call("search_knowledge_base", query=objective[:200])
        if service and "get_service_status" not in results:
            return _call("get_service_status", service_name=service)

        status_msg = results.get("get_service_status")
        status = json.loads(status_msg.content) if status_msg and not status_msg.is_error else None
        if (
            status
            and status["status"] in ("DEGRADED", "DOWN")
            and _WANTS_INCIDENT.search(objective)
            and "create_incident" not in results
        ):
            return _call(
                "create_incident",
                title=f"{status['service_name']} is {status['status']}",
                description=_ticket(status),
                severity=severity_for(status),
            )

        lines = []
        if status:
            lines += [
                f"{status['service_name']} is {status['status']} "
                f"({status['tier']} tier, owner: {status['owner_team']}).",
                f"Evidence: {_evidence(status)}.",
                f"Notes: {status.get('notes') or 'none'}",
            ]
        elif status_msg:
            failure = json.loads(status_msg.content)
            lines.append(f"Status check failed for {service}: {failure['message']}")
        if (kb := results.get("search_knowledge_base")) and not kb.is_error:
            docs = json.loads(kb.content).get("documents", [])
            lines.append("Related docs:" if docs else "Related docs: none")
            lines += [f"- {d['id']} {d['title']}" for d in docs]
        if inc := results.get("create_incident"):
            result = json.loads(inc.content)
            if inc.is_error:
                lines.append(f"Incident not created: {result['message']}")
            else:
                lines.append(
                    f"Incident created: {result['incident_id']} ({result['severity']}) \"{result['title']}\""
                )
        return LLMResponse(content="\n".join(lines) or f"No information found for: {objective}", stop_reason="stop")
