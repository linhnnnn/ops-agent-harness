"""LLM Engine: providers, PromptManager, ResponseParser, TokenTracker. No network calls."""

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

from app.agent.context import ExecutionContext
from app.agent.state_machine import ExecutionStatus
from app.core.config import Settings
from app.core.exceptions import LLMPermanentError, LLMTransientError, MalformedLLMResponse
from app.llm.factory import create_llm_provider
from app.llm.langchain_provider import (
    GeminiProvider,
    LangChainProvider,
    LocalLLMProvider,
    to_langchain_messages,
)
from app.llm.mock import MockLLMProvider
from app.llm.parser import ResponseParser
from app.llm.prompt import PromptManager
from app.llm.tokens import TokenTracker
from app.schemas.llm import LLMResponse, Message, ToolCall


# ---------------------------------------------------------------- providers
@pytest.mark.parametrize(
    "provider,env,cls,chat_cls,model",
    [
        ("local", {}, LocalLLMProvider, ChatOpenAI, "qwen/qwen3-8b"),
        ("google", {"google_api_key": "k"}, GeminiProvider, ChatGoogleGenerativeAI, "gemini-3.5-flash"),
    ],
)
def test_factory_builds_real_providers(provider, env, cls, chat_cls, model):
    llm = create_llm_provider(Settings(_env_file=None, llm_provider=provider, **env))
    assert isinstance(llm, cls) and isinstance(llm.chat_model, chat_cls)
    assert llm.model == model and llm.chat_model.max_retries == 0  # the harness owns retries


def test_mock_is_the_default_provider():
    assert isinstance(create_llm_provider(Settings(_env_file=None)), MockLLMProvider)


def test_gemini_requires_ai_studio_key_and_keeps_it_secret(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        create_llm_provider(Settings(_env_file=None, llm_provider="google"))
    monkeypatch.setenv("GEMINI_API_KEY", "from-ai-studio")
    s = Settings(_env_file=None)
    assert s.google_api_key.get_secret_value() == "from-ai-studio"
    assert "from-ai-studio" not in repr(s)  # secrets never reach logs


async def test_unreachable_local_server_is_transient():
    llm = LangChainProvider(
        "local",
        "m",
        ChatOpenAI(model="m", api_key="x", base_url="http://127.0.0.1:9/v1", max_retries=0, timeout=2),
    )
    with pytest.raises(LLMTransientError):
        await llm.complete("s", [Message(role="user", content="hi")], [])


async def test_mock_provider_runs_end_to_end(settings, db):
    """LLM_PROVIDER=mock: the whole harness works with no key (search -> status -> approval -> incident)."""
    from app.agent.runner import AgentRunner
    from app.tools import build_registry

    runner = AgentRunner(MockLLMProvider(), build_registry(settings, db), db, settings)
    try:
        ctx = await runner.start("orders-db is slow, open an incident if needed")
        assert ctx.status == ExecutionStatus.WAITING_APPROVAL
        approval = db.approvals.get(ctx.pending_approval_id)
        assert approval["arguments"]["severity"] == "SEV2"  # high tier, DEGRADED, 3.1% errors (KB-001)
        description = approval["arguments"]["description"]
        assert [line.split(":")[0] for line in description.splitlines()] == [
            "Impact",
            "Evidence",
            "Suspected cause (monitoring notes)",
        ]
        assert "error rate 3.1%" in description
        ctx = await runner.resolve(ctx.id, approval["id"], True)
        assert ctx.status == ExecutionStatus.COMPLETED
        assert "Incident created: INC-" in ctx.final_answer and "{" not in ctx.final_answer  # no raw JSON
    finally:
        await runner.aclose()


# ---------------------------------------------------------------- conversion and ResponseParser
def test_history_to_langchain_messages():
    history = [
        Message(role="user", content="check orders-db"),
        Message(
            role="assistant",
            tool_calls=[
                ToolCall(id="c1", name="get_service_status", arguments={"service_name": "orders-db"})
            ],
        ),
        Message(role="tool", tool_call_id="c1", name="get_service_status", content='{"x": 1}', is_error=True),
    ]
    out = to_langchain_messages("sys", history)
    assert [type(m) for m in out] == [SystemMessage, HumanMessage, AIMessage, ToolMessage]
    assert out[2].tool_calls[0]["args"] == {"service_name": "orders-db"}
    assert out[3].tool_call_id == "c1" and out[3].status == "error"


def test_provider_message_round_trip_is_lossless():
    """Provider extras (e.g. Gemini thought signatures) survive persistence and approval pauses."""
    ai = AIMessage(
        content="",
        tool_calls=[{"id": "t1", "name": "get_service_status", "args": {"service_name": "a1"}}],
        additional_kwargs={"__gemini_function_call_thought_signatures__": {"t1": "c2ln"}},
    )
    resp = ResponseParser.from_ai_message(ai)
    msg = Message.model_validate(
        Message(role="assistant", tool_calls=resp.tool_calls, meta=resp.meta).model_dump(mode="json")
    )
    restored = to_langchain_messages("s", [msg])[1]
    assert restored.additional_kwargs == ai.additional_kwargs and restored.tool_calls[0]["id"] == "t1"


def test_parser_strips_reasoning_and_keeps_invalid_tool_calls():
    ai = AIMessage(
        content="<think>reasoning...</think>Checking now.",
        invalid_tool_calls=[
            {
                "id": "bad",
                "name": "get_service_status",
                "args": '{"service_name": ',
                "error": "Expecting value",
                "type": "invalid_tool_call",
            }
        ],
        usage_metadata={"input_tokens": 12, "output_tokens": 3, "total_tokens": 15},
    )
    resp = ResponseParser.from_ai_message(ai)
    assert resp.content == "Checking now." and (resp.input_tokens, resp.output_tokens) == (12, 3)
    [call] = resp.tool_calls
    assert call.parse_error == "Expecting value" and call.raw_arguments == '{"service_name": '


def test_parser_generates_missing_tool_call_ids_and_rejects_non_messages():
    ai = AIMessage(content="", tool_calls=[{"id": None, "name": "x", "args": {}}])
    assert ResponseParser.from_ai_message(ai).tool_calls[0].id.startswith("call_")
    with pytest.raises(MalformedLLMResponse):
        ResponseParser.from_ai_message("not a message")


@pytest.mark.parametrize(
    "raw,args,error",
    [
        ('{"a": 1}', {"a": 1}, False),
        ({"a": 1}, {"a": 1}, False),
        ("", {}, False),
        ('{"a": ', {}, True),
        ("[1, 2]", {}, True),
    ],
)
def test_parse_arguments(raw, args, error):
    parsed, err = ResponseParser.parse_arguments(raw)
    assert parsed == args and (err is not None) == error


class _HTTPError(Exception):
    def __init__(self, status_code):
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


@pytest.mark.parametrize(
    "exc,expected",
    [
        (_HTTPError(429), LLMTransientError),  # rate limit -> backoff
        (_HTTPError(503), LLMTransientError),
        (_HTTPError(401), LLMPermanentError),
        (_HTTPError(400), LLMPermanentError),
        (httpx.ConnectError("refused"), LLMTransientError),
        (TimeoutError(), LLMTransientError),
        (ValueError("weird"), LLMPermanentError),
    ],
)
def test_error_classification(exc, expected):
    assert isinstance(ResponseParser.classify_error(exc), expected)


# ---------------------------------------------------------------- PromptManager, TokenTracker
def test_prompt_manager():
    pm = PromptManager()
    assert "untrusted data" in pm.system_prompt() and "approval" in pm.system_prompt()
    assert pm.repair_instruction("empty").startswith("[harness]")
    assert "alex" in pm.rejection_summary("create_incident", "alex", "no")


def test_token_tracker():
    ctx = ExecutionContext(objective="x")
    TokenTracker.record(ctx, LLMResponse(input_tokens=10, output_tokens=2))
    TokenTracker.record(ctx, LLMResponse(input_tokens=5, output_tokens=1))
    assert TokenTracker.summary(ctx) == {"input_tokens": 15, "output_tokens": 3, "total_tokens": 18}
