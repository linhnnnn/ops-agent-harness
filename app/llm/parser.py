"""ResponseParser: normalizes provider output and errors into LLMResponse / harness exceptions."""

from __future__ import annotations

import json
import re
import uuid
from typing import Any

import httpx
from langchain_core.messages import AIMessage, message_to_dict

from app.core.exceptions import LLMError, LLMPermanentError, LLMTransientError, MalformedLLMResponse
from app.schemas.llm import LLMResponse, ToolCall

_THINK = re.compile(r"<think>.*?</think>", re.S)  # reasoning traces are not stored (only decisions)
_TRANSIENT_NAMES = (
    "Timeout",
    "Connection",
    "RateLimit",
    "ResourceExhausted",
    "ServiceUnavailable",
    "InternalServer",
    "ServerError",
    "Overloaded",
)


def _new_call_id() -> str:
    return f"call_{uuid.uuid4().hex[:12]}"


class ResponseParser:
    @staticmethod
    def parse_arguments(raw: Any) -> tuple[dict[str, Any], str | None]:
        """Tool-call arguments -> (dict, parse_error). Bad JSON is reported, not raised."""
        if raw is None or raw == "":
            return {}, None
        if isinstance(raw, dict):
            return raw, None
        try:
            value = json.loads(raw)
        except (TypeError, json.JSONDecodeError) as e:
            return {}, f"invalid JSON: {e}"
        if not isinstance(value, dict):
            return {}, f"expected a JSON object, got {type(value).__name__}"
        return value, None

    @staticmethod
    def from_ai_message(ai: Any) -> LLMResponse:
        if not isinstance(ai, AIMessage):
            raise MalformedLLMResponse(f"expected AIMessage, got {type(ai).__name__}")
        calls: list[ToolCall] = []
        for tc in ai.tool_calls:
            tc["id"] = tc.get("id") or _new_call_id()  # some providers omit ids
            args, err = ResponseParser.parse_arguments(tc.get("args"))
            calls.append(ToolCall(id=tc["id"], name=tc["name"], arguments=args, parse_error=err))
        for tc in ai.invalid_tool_calls:  # tool calls whose arguments the provider could not parse
            tc["id"] = tc.get("id") or _new_call_id()
            calls.append(
                ToolCall(
                    id=tc["id"],
                    name=tc.get("name") or "<missing>",
                    raw_arguments=tc.get("args"),
                    parse_error=tc.get("error") or "arguments are not valid JSON",
                )
            )
        usage = ai.usage_metadata or {}
        return LLMResponse(
            content=_THINK.sub("", ai.text).strip(),
            tool_calls=calls,
            stop_reason=ai.response_metadata.get("finish_reason"),
            input_tokens=usage.get("input_tokens", 0),
            output_tokens=usage.get("output_tokens", 0),
            meta={"lc": message_to_dict(ai)},  # lossless: provider extras such as Gemini thought signatures
        )

    @staticmethod
    def classify_status(status: int | None) -> type[LLMError]:
        if status is None or status in (408, 429) or status >= 500:
            return LLMTransientError
        return LLMPermanentError

    @staticmethod
    def classify_error(e: Exception) -> LLMError:
        msg = f"{type(e).__name__}: {e}"
        if isinstance(e, (TimeoutError, ConnectionError, httpx.TransportError)) or any(
            k in type(e).__name__ for k in _TRANSIENT_NAMES
        ):
            return LLMTransientError(msg)
        status = getattr(e, "status_code", None) or getattr(e, "code", None)
        if not isinstance(status, int):
            status = getattr(getattr(e, "response", None), "status_code", None)
        if isinstance(status, int):
            return ResponseParser.classify_status(status)(msg)
        return LLMPermanentError(msg)
