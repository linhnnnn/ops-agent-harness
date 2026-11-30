"""Real LLM providers through LangChain chat models.

* LocalLLMProvider  -> ChatOpenAI pointed at an OpenAI-compatible local server (LM Studio, Ollama, vLLM)
* GeminiProvider    -> ChatGoogleGenerativeAI (Gemini via Google AI Studio)
"""

from __future__ import annotations

from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    messages_from_dict,
)

from app.core.config import Settings
from app.llm.base import BaseLLMProvider
from app.llm.parser import ResponseParser
from app.schemas.llm import LLMResponse, Message


def to_langchain_messages(system: str, messages: list[Message]) -> list[BaseMessage]:
    out: list[BaseMessage] = [SystemMessage(system)]
    for m in messages:
        if m.role == "assistant":
            if lc := m.meta.get("lc"):  # replay the provider's original message (keeps provider extras)
                out.append(messages_from_dict([lc])[0])
            else:
                out.append(
                    AIMessage(
                        content=m.content,
                        tool_calls=[
                            {"id": c.id, "name": c.name, "args": c.arguments, "type": "tool_call"}
                            for c in m.tool_calls
                        ],
                    )
                )
        elif m.role == "tool":
            out.append(
                ToolMessage(
                    content=m.content,
                    tool_call_id=m.tool_call_id,
                    name=m.name,
                    status="error" if m.is_error else "success",
                )
            )
        else:
            out.append(HumanMessage(m.content))
    return out


def to_tool_specs(specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {"name": s["name"], "description": s["description"], "parameters": s["parameters"]},
        }
        for s in specs
    ]


class LangChainProvider(BaseLLMProvider):
    def __init__(self, provider: str, model: str, chat_model: BaseChatModel):
        self.provider = provider
        self.model = model
        self.chat_model = chat_model

    async def complete(
        self, system: str, messages: list[Message], tools: list[dict[str, Any]]
    ) -> LLMResponse:
        runnable = self.chat_model.bind_tools(to_tool_specs(tools)) if tools else self.chat_model
        try:
            ai = await runnable.ainvoke(to_langchain_messages(system, messages))
        except Exception as e:
            raise ResponseParser.classify_error(e) from e
        return ResponseParser.from_ai_message(ai)


def _common(settings: Settings) -> dict[str, Any]:
    # client-level retries are disabled: the harness owns retries so every attempt shows up in the trace
    common: dict[str, Any] = {"timeout": settings.llm_timeout_seconds, "max_retries": 0}
    if settings.llm_temperature is not None:
        common["temperature"] = settings.llm_temperature
    return common


class LocalLLMProvider(LangChainProvider):
    def __init__(self, settings: Settings):
        from langchain_openai import ChatOpenAI

        chat = ChatOpenAI(
            model=settings.model_name,
            base_url=settings.local_llm_base_url,
            api_key=settings.local_llm_api_key,
            max_tokens=settings.llm_max_tokens,
            **_common(settings),
        )
        super().__init__("local", settings.model_name, chat)


class GeminiProvider(LangChainProvider):
    def __init__(self, settings: Settings):
        from langchain_google_genai import ChatGoogleGenerativeAI

        if settings.google_api_key is None:
            raise ValueError("GEMINI_API_KEY (or GOOGLE_API_KEY) must be set for LLM_PROVIDER=google")
        chat = ChatGoogleGenerativeAI(
            model=settings.model_name,
            google_api_key=settings.google_api_key,
            max_output_tokens=settings.llm_max_tokens,
            **_common(settings),
        )
        super().__init__("google", settings.model_name, chat)
