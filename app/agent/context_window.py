"""ContextWindow: what the model is sent. When the history grows too long, older tool results are shortened.

Only the view sent to the LLM changes; the stored history and the trace stay complete. The objective, the model's own
turns and the most recent tool results are never shortened.
"""

from __future__ import annotations

from app.schemas.llm import Message

KEEP_RECENT_RESULTS = 2
SHORTENED_CHARS = 300
MARKER = " … [older result shortened by the harness to save context]"


class ContextWindow:
    def __init__(self, max_chars: int):
        self.max_chars = max_chars

    def view(self, messages: list[Message]) -> tuple[list[Message], int]:
        """Return (messages to send, number of tool results shortened)."""
        if sum(len(m.content) for m in messages) <= self.max_chars:
            return messages, 0
        older = [i for i, m in enumerate(messages) if m.role == "tool"][:-KEEP_RECENT_RESULTS]
        out, shortened = list(messages), 0
        for i in older:
            content = messages[i].content
            if len(content) > SHORTENED_CHARS + len(MARKER):
                out[i] = messages[i].model_copy(update={"content": content[:SHORTENED_CHARS] + MARKER})
                shortened += 1
        return out, shortened
