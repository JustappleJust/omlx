# SPDX-License-Identifier: Apache-2.0
"""OpenAI Chat Completions on both sides of the gateway."""

import json
import logging
import time
import uuid

from ..hub import (
    Finish,
    GatewayUpstreamError,
    HubEvent,
    HubResponse,
    ReasoningDelta,
    TextDelta,
    ToolCall,
    Usage,
)

logger = logging.getLogger(__name__)

_FORWARDED_FIELDS = (
    "temperature",
    "top_p",
    "stop",
    "presence_penalty",
    "frequency_penalty",
    "seed",
    "tool_choice",
    "response_format",
    "reasoning_effort",
    "parallel_tool_calls",
    "user",
)
_CONTENT_PART_TYPES = {"text", "image_url", "input_audio", "file"}


def _content(content: object) -> object:
    if not isinstance(content, list):
        return content
    parts = []
    for part in content:
        kind = part.get("type")
        if kind == "image" and part.get("image"):
            parts.append({"type": "image_url", "image_url": {"url": part["image"]}})
        elif kind in _CONTENT_PART_TYPES:
            parts.append(part)
        else:
            logger.debug("Dropping %s content part for an OpenAI provider", kind)
    return parts


def _message(message: dict) -> dict:
    result = {"role": message["role"], "content": _content(message.get("content"))}
    if message.get("tool_calls"):
        result["tool_calls"] = [
            {
                "id": call["id"],
                "type": "function",
                "function": {
                    "name": call["function"]["name"],
                    "arguments": call["function"]["arguments"],
                },
            }
            for call in message["tool_calls"]
        ]
    for key in ("tool_call_id", "name"):
        if message.get(key):
            result[key] = message[key]
    return result


def upstream_request(hub: dict, model: str, *, stream: bool, token_field: str) -> dict:
    """Build an OpenAI Chat Completions body from a hub request.

    ``token_field`` names the output-token limit field the provider accepts.
    """
    body: dict = {
        "model": model,
        "messages": [_message(m) for m in hub["messages"]],
        "stream": stream,
    }
    if stream:
        body["stream_options"] = {"include_usage": True}
    for key in _FORWARDED_FIELDS:
        if hub.get(key) is not None:
            body[key] = hub[key]
    max_tokens = hub.get("max_completion_tokens") or hub.get("max_tokens")
    if max_tokens:
        body[token_field] = max_tokens
    if hub.get("tools"):
        body["tools"] = [
            {"type": "function", "function": tool["function"]}
            for tool in hub["tools"]
            if tool.get("type", "function") == "function"
        ]
    structured = hub.get("structured_outputs") or {}
    schema = structured.get("json")
    if "response_format" not in body and schema is not None:
        if isinstance(schema, str):
            schema = json.loads(schema)
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "response", "schema": schema},
        }
    return body


def parse_usage(data: dict | None) -> Usage:
    """Read an OpenAI usage object."""
    if not data:
        return Usage()
    prompt_details = data.get("prompt_tokens_details") or {}
    completion_details = data.get("completion_tokens_details") or {}
    return Usage(
        prompt_tokens=data.get("prompt_tokens") or 0,
        completion_tokens=data.get("completion_tokens") or 0,
        cached_tokens=prompt_details.get("cached_tokens") or 0,
        reasoning_tokens=completion_details.get("reasoning_tokens") or 0,
    )


def _reasoning(message: dict) -> str:
    return message.get("reasoning_content") or message.get("reasoning") or ""


def parse_response(data: dict) -> HubResponse:
    """Read a non-streamed Chat Completions response."""
    choice = data["choices"][0]
    message = choice.get("message") or {}
    return HubResponse(
        text=message.get("content") or "",
        reasoning=_reasoning(message),
        tool_calls=[
            ToolCall(
                id=call.get("id") or f"call_{uuid.uuid4().hex[:24]}",
                name=call["function"]["name"],
                arguments=call["function"].get("arguments") or "{}",
            )
            for call in message.get("tool_calls") or []
        ],
        finish_reason=choice.get("finish_reason") or "stop",
        usage=parse_usage(data.get("usage")),
    )


class StreamDecoder:
    """Turn Chat Completions SSE frames into hub events."""

    def __init__(self) -> None:
        self._calls: dict[int, dict] = {}
        self._finish: str | None = None

    def feed(self, event: str | None, data: str) -> list[HubEvent]:
        if data == "[DONE]":
            return []
        chunk = json.loads(data)
        if "error" in chunk:
            error = chunk["error"]
            message = error.get("message") if isinstance(error, dict) else error
            raise GatewayUpstreamError(502, str(message))
        events: list[HubEvent] = []
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            reasoning = _reasoning(delta)
            if reasoning:
                events.append(ReasoningDelta(reasoning))
            if delta.get("content"):
                events.append(TextDelta(delta["content"]))
            for position, call in enumerate(delta.get("tool_calls") or []):
                slot = self._calls.setdefault(
                    call.get("index", position), {"id": "", "name": "", "arguments": ""}
                )
                function = call.get("function") or {}
                slot["id"] = call.get("id") or slot["id"]
                slot["name"] += function.get("name") or ""
                slot["arguments"] += function.get("arguments") or ""
            if choice.get("finish_reason"):
                self._finish = choice["finish_reason"]
        if chunk.get("usage"):
            events.append(parse_usage(chunk["usage"]))
        return events

    def close(self) -> list[HubEvent]:
        events: list[HubEvent] = [
            ToolCall(
                id=slot["id"] or f"call_{uuid.uuid4().hex[:24]}",
                name=slot["name"],
                arguments=slot["arguments"] or "{}",
            )
            for _, slot in sorted(self._calls.items())
        ]
        events.append(Finish(self._finish or "stop"))
        return events


def _usage_body(usage: Usage) -> dict:
    return {
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.prompt_tokens + usage.completion_tokens,
        "prompt_tokens_details": {"cached_tokens": usage.cached_tokens},
        "completion_tokens_details": {"reasoning_tokens": usage.reasoning_tokens},
    }


def _tool_call_body(call: ToolCall) -> dict:
    return {
        "id": call.id,
        "type": "function",
        "function": {"name": call.name, "arguments": call.arguments},
    }


def render_response(response: HubResponse, model: str) -> dict:
    """Serialize a hub response as a Chat Completions response."""
    message: dict = {"role": "assistant", "content": response.text or None}
    if response.reasoning:
        message["reasoning_content"] = response.reasoning
    if response.tool_calls:
        message["tool_calls"] = [_tool_call_body(c) for c in response.tool_calls]
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {"index": 0, "message": message, "finish_reason": response.finish_reason}
        ],
        "usage": _usage_body(response.usage),
    }


class ChunkBuilder:
    """Turn hub events into Chat Completions chunk dicts."""

    def __init__(self, model: str, *, include_usage: bool) -> None:
        self.model = model
        self.include_usage = include_usage
        self._id = f"chatcmpl-{uuid.uuid4().hex}"
        self._created = int(time.time())
        self._tool_index = 0

    def _chunk(self, delta: dict, finish_reason: str | None = None) -> dict:
        return {
            "id": self._id,
            "object": "chat.completion.chunk",
            "created": self._created,
            "model": self.model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }

    def start(self) -> dict:
        return self._chunk({"role": "assistant", "content": ""})

    def build(self, event: HubEvent) -> dict | None:
        if isinstance(event, TextDelta):
            return self._chunk({"content": event.text})
        if isinstance(event, ReasoningDelta):
            return self._chunk({"reasoning_content": event.text})
        if isinstance(event, ToolCall):
            body = {"index": self._tool_index, **_tool_call_body(event)}
            self._tool_index += 1
            return self._chunk({"tool_calls": [body]})
        if isinstance(event, Finish):
            return self._chunk({}, event.reason)
        if not self.include_usage:
            return None
        chunk = self._chunk({})
        chunk["choices"] = []
        chunk["usage"] = _usage_body(event)
        return chunk


def _frame(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


class StreamEncoder:
    """Render hub events as a Chat Completions SSE stream."""

    def __init__(self, model: str, *, include_usage: bool) -> None:
        self._builder = ChunkBuilder(model, include_usage=include_usage)

    def start(self) -> str:
        return _frame(self._builder.start())

    def encode(self, event: HubEvent) -> str:
        chunk = self._builder.build(event)
        return _frame(chunk) if chunk is not None else ""

    def close(self) -> str:
        return "data: [DONE]\n\n"

    def error(self, status_code: int, message: str) -> str:
        return _frame(
            {"error": {"message": message, "type": "api_error", "code": status_code}}
        )
