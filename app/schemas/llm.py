"""Provider-neutral LLM data: messages, tool calls, normalized responses."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ToolCall(BaseModel):
    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    raw_arguments: str | None = None  # original text from the LLM when it was not valid JSON
    parse_error: str | None = None
    seq: str = ""  # set by the harness ("<step>.<index>"): provider ids are not trusted to be unique


class Message(BaseModel):
    role: Literal["user", "assistant", "tool"]
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None  # tool name, for role == "tool"
    is_error: bool = False
    meta: dict[str, Any] = Field(default_factory=dict)  # original provider message (lossless round trip)


class LLMResponse(BaseModel):
    """What ResponseParser produces from any provider."""

    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    stop_reason: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    meta: dict[str, Any] = Field(default_factory=dict)
