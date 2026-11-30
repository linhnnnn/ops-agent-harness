"""All harness exceptions. Each one maps to a well-defined outcome (see agent/loop.py)."""


class HarnessError(Exception):
    pass


# ---- LLM
class LLMError(HarnessError):
    """Base LLM failure."""


class LLMTransientError(LLMError):
    """Rate limit, 5xx, network, timeout: retried with backoff."""


class LLMPermanentError(LLMError):
    """Auth, bad request, unknown model: the execution fails."""


class MalformedLLMResponse(LLMError):
    """The model returned something we cannot interpret: the model is asked to answer again (bounded)."""


# ---- Tools
class ToolError(HarnessError):
    """Permanent tool failure (e.g. not found). Never retried."""


class TransientToolError(ToolError):
    """Temporary tool failure (e.g. 503). Retried when the tool's policy allows it."""


# ---- Execution control
class ExecutionTimeout(HarnessError):
    """The execution deadline was reached (deliberately not a TimeoutError, so it is never retried)."""


class LimitReached(HarnessError):
    """A step, tool-call or token limit was reached."""


class PolicyViolation(HarnessError):
    """A safety rule was broken (e.g. the payload to execute differs from the approved payload)."""


class ApprovalConflict(HarnessError):
    """Approval not found for this execution, or already resolved."""


class InvalidTransition(HarnessError):
    """The state machine refused a status change."""
