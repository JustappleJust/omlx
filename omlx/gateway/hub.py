# SPDX-License-Identifier: Apache-2.0
"""Format-neutral generation results shared by all gateway converters.

Requests converge on an OpenAI Chat Completions body (a plain dict). Results
converge on the types below: a stream is a sequence of events, and a full
response is the same content collected in one object. Tool calls are always
complete, never argument fragments.
"""

import json
from dataclasses import dataclass, field


@dataclass
class TextDelta:
    text: str


@dataclass
class ReasoningDelta:
    text: str


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # JSON object text


@dataclass
class Finish:
    reason: str  # "stop", "length", "tool_calls" or "content_filter"


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0


HubEvent = TextDelta | ReasoningDelta | ToolCall | Finish | Usage


@dataclass
class HubResponse:
    """A complete, non-streamed generation."""

    text: str = ""
    reasoning: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str = "stop"
    usage: Usage = field(default_factory=Usage)

    def events(self) -> list[HubEvent]:
        """Express the response as the stream that would have produced it."""
        result: list[HubEvent] = []
        if self.reasoning:
            result.append(ReasoningDelta(self.reasoning))
        if self.text:
            result.append(TextDelta(self.text))
        result.extend(self.tool_calls)
        result.append(Finish(self.finish_reason))
        result.append(self.usage)
        return result


class GatewayUpstreamError(Exception):
    """An upstream provider reported an error, before or during a stream."""

    def __init__(self, status_code: int, message: str):
        self.status_code = status_code
        self.message = message
        super().__init__(message)


def message_text(content: object) -> str:
    """Join the text of an OpenAI message content value."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "".join(
        part.get("text") or ""
        for part in content
        if isinstance(part, dict) and part.get("type") in ("text", "input_text")
    )


def parse_arguments(arguments: str) -> dict:
    """Decode tool-call arguments, treating blank text as no arguments."""
    if not arguments.strip():
        return {}
    value = json.loads(arguments)
    if not isinstance(value, dict):
        raise ValueError("Tool arguments must be a JSON object")
    return value


def split_data_url(url: str) -> tuple[str, str] | None:
    """Return (media_type, base64 data) of a data URL, or None for other URLs."""
    if not url.startswith("data:"):
        return None
    header, _, data = url.partition(",")
    media_type = header[5:].split(";", 1)[0] or "application/octet-stream"
    return media_type, data
