# SPDX-License-Identifier: Apache-2.0
"""Anthropic Messages on both sides of the gateway."""

import json
import logging
import uuid

from ...api.anthropic_utils import format_sse_event, map_finish_reason_to_stop_reason
from ..hub import (
    Finish,
    GatewayUpstreamError,
    HubEvent,
    HubResponse,
    ReasoningDelta,
    TextDelta,
    ToolCall,
    Usage,
    message_text,
    parse_arguments,
    split_data_url,
)

logger = logging.getLogger(__name__)

_STOP_REASONS = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "pause_turn": "stop",
    "max_tokens": "length",
    "model_context_window_exceeded": "length",
    "tool_use": "tool_calls",
    "refusal": "content_filter",
}
# Anthropic requires a thinking budget of at least 1024 tokens.
_MIN_THINKING_BUDGET = 1024
_EFFORT_BUDGETS = {"minimal": 1024, "low": 2048, "medium": 8192, "high": 24576}


# ---------------------------------------------------------------------------
# Inbound: Anthropic request -> hub request
# ---------------------------------------------------------------------------


def _block_text(content: object) -> str:
    if isinstance(content, str):
        return content
    return "".join(
        block.get("text") or ""
        for block in content or []
        if block.get("type") == "text"
    )


def _image_part(source: dict) -> dict | None:
    if source.get("type") == "base64":
        url = f"data:{source.get('media_type', 'image/png')};base64,{source['data']}"
    elif source.get("type") == "url":
        url = source["url"]
    else:
        return None
    return {"type": "image_url", "image_url": {"url": url}}


def _document_part(block: dict) -> dict | None:
    source = block.get("source") or {}
    if source.get("type") == "text":
        return {"type": "text", "text": source.get("data", "")}
    if source.get("type") == "base64":
        media_type = source.get("media_type", "application/pdf")
        return {
            "type": "file",
            "file": {
                "filename": block.get("title") or "document",
                "file_data": f"data:{media_type};base64,{source['data']}",
            },
        }
    return None


def _user_messages(content: list) -> list[dict]:
    messages: list[dict] = []
    parts: list[dict] = []
    for block in content:
        kind = block.get("type")
        if kind == "tool_result":
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": block["tool_use_id"],
                    "content": _block_text(block.get("content")),
                }
            )
            continue
        part = None
        if kind == "text":
            part = {"type": "text", "text": block.get("text", "")}
        elif kind == "image":
            part = _image_part(block.get("source") or {})
        elif kind == "document":
            part = _document_part(block)
        if part is None:
            logger.debug("Dropping Anthropic %s block during conversion", kind)
            continue
        parts.append(part)
    if parts:
        if all(p["type"] == "text" for p in parts):
            messages.append({"role": "user", "content": message_text(parts)})
        else:
            messages.append({"role": "user", "content": parts})
    return messages


def _assistant_message(content: list) -> dict:
    text: list[str] = []
    reasoning: list[str] = []
    calls: list[dict] = []
    for block in content:
        kind = block.get("type")
        if kind == "text":
            text.append(block.get("text", ""))
        elif kind == "thinking":
            reasoning.append(block.get("thinking", ""))
        elif kind == "tool_use":
            calls.append(
                {
                    "id": block["id"],
                    "type": "function",
                    "function": {
                        "name": block["name"],
                        "arguments": json.dumps(block.get("input") or {}),
                    },
                }
            )
        else:
            logger.debug("Dropping Anthropic %s block during conversion", kind)
    message: dict = {"role": "assistant", "content": "".join(text) or None}
    if reasoning:
        message["reasoning_content"] = "".join(reasoning)
    if calls:
        message["tool_calls"] = calls
    return message


def _tool_choice_to_hub(choice: dict) -> object:
    kind = choice.get("type")
    if kind == "tool":
        return {"type": "function", "function": {"name": choice["name"]}}
    return {"any": "required", "none": "none"}.get(kind, "auto")


def hub_request(body: dict) -> dict:
    """Convert an Anthropic Messages request to a hub request."""
    messages: list[dict] = []
    system = body.get("system")
    if system:
        messages.append({"role": "system", "content": _block_text(system)})
    for message in body["messages"]:
        content = message.get("content")
        if isinstance(content, str):
            messages.append({"role": message["role"], "content": content})
        elif message["role"] == "assistant":
            messages.append(_assistant_message(content))
        else:
            messages.extend(_user_messages(content))
    hub: dict = {"messages": messages, "max_tokens": body.get("max_tokens")}
    for source, target in (
        ("temperature", "temperature"),
        ("top_p", "top_p"),
        ("top_k", "top_k"),
        ("stop_sequences", "stop"),
    ):
        if body.get(source) is not None:
            hub[target] = body[source]
    tools = [
        {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool.get("description", ""),
                "parameters": tool["input_schema"],
            },
        }
        for tool in body.get("tools") or []
        if "input_schema" in tool
    ]
    if tools:
        hub["tools"] = tools
    choice = body.get("tool_choice")
    if choice:
        hub["tool_choice"] = _tool_choice_to_hub(choice)
        if choice.get("disable_parallel_tool_use"):
            hub["parallel_tool_calls"] = False
    thinking = body.get("thinking") or {}
    if thinking.get("type") == "enabled":
        hub["thinking_budget"] = thinking.get("budget_tokens")
    return hub


# ---------------------------------------------------------------------------
# Outbound: hub request -> Anthropic request
# ---------------------------------------------------------------------------


def _hub_image(url: str) -> dict:
    data = split_data_url(url)
    if data is None:
        return {"type": "image", "source": {"type": "url", "url": url}}
    media_type, payload = data
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": media_type, "data": payload},
    }


def _hub_file(file: dict) -> dict | None:
    data = split_data_url(file.get("file_data") or "")
    if data is None:
        return None
    media_type, payload = data
    if media_type.startswith("text/"):
        return None
    return {
        "type": "document",
        "source": {"type": "base64", "media_type": media_type, "data": payload},
    }


def _hub_user_blocks(content: object) -> list[dict]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    blocks: list[dict] = []
    for part in content or []:
        kind = part.get("type")
        block = None
        if kind == "text":
            block = {"type": "text", "text": part.get("text", "")}
        elif kind == "image_url":
            block = _hub_image(part["image_url"]["url"])
        elif kind == "image" and part.get("image"):
            block = _hub_image(part["image"])
        elif kind == "file":
            block = _hub_file(part.get("file") or {})
        if block is None:
            raise ValueError(f"Anthropic providers do not accept {kind} content")
        blocks.append(block)
    return blocks


def _append(messages: list[dict], role: str, blocks: list[dict]) -> None:
    if not blocks:
        return
    if messages and messages[-1]["role"] == role:
        messages[-1]["content"].extend(blocks)
    else:
        messages.append({"role": role, "content": blocks})


def upstream_request(
    hub: dict, model: str, *, stream: bool, default_max_tokens: int
) -> dict:
    """Build an Anthropic Messages body from a hub request."""
    system: list[str] = []
    messages: list[dict] = []
    for message in hub["messages"]:
        role = message["role"]
        content = message.get("content")
        if role in ("system", "developer"):
            system.append(message_text(content))
        elif role == "tool":
            _append(
                messages,
                "user",
                [
                    {
                        "type": "tool_result",
                        "tool_use_id": message["tool_call_id"],
                        "content": message_text(content),
                    }
                ],
            )
        elif role == "assistant":
            blocks: list[dict] = []
            text = message_text(content)
            if text:
                blocks.append({"type": "text", "text": text})
            for call in message.get("tool_calls") or []:
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": call["id"],
                        "name": call["function"]["name"],
                        "input": parse_arguments(call["function"]["arguments"]),
                    }
                )
            _append(messages, "assistant", blocks)
        else:
            _append(messages, "user", _hub_user_blocks(content))
    max_tokens = (
        hub.get("max_tokens") or hub.get("max_completion_tokens") or default_max_tokens
    )
    body: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": stream,
    }
    if system:
        body["system"] = "\n\n".join(s for s in system if s)
    for key in ("temperature", "top_p", "top_k"):
        if hub.get(key) is not None:
            body[key] = hub[key]
    stop = hub.get("stop")
    if stop:
        body["stop_sequences"] = [stop] if isinstance(stop, str) else stop
    tools = [
        {
            "name": tool["function"]["name"],
            "description": tool["function"].get("description", ""),
            "input_schema": tool["function"].get("parameters")
            or {"type": "object", "properties": {}},
        }
        for tool in hub.get("tools") or []
        if tool.get("type", "function") == "function"
    ]
    if tools:
        body["tools"] = tools
    choice = hub.get("tool_choice")
    if isinstance(choice, dict):
        body["tool_choice"] = {"type": "tool", "name": choice["function"]["name"]}
    elif choice:
        body["tool_choice"] = {"type": {"required": "any"}.get(choice, choice)}
    if hub.get("parallel_tool_calls") is False and tools:
        body.setdefault("tool_choice", {"type": "auto"})
        body["tool_choice"]["disable_parallel_tool_use"] = True
    budget = hub.get("thinking_budget")
    if budget is None and isinstance(hub.get("reasoning_effort"), str):
        budget = _EFFORT_BUDGETS.get(hub["reasoning_effort"])
    if budget:
        budget = min(budget, max_tokens - 1)
        if budget >= _MIN_THINKING_BUDGET:
            body["thinking"] = {"type": "enabled", "budget_tokens": budget}
    return body


# ---------------------------------------------------------------------------
# Upstream responses -> hub
# ---------------------------------------------------------------------------


def parse_usage(data: dict | None) -> Usage:
    """Read an Anthropic usage object; prompt tokens include cache reads."""
    if not data:
        return Usage()
    cached = data.get("cache_read_input_tokens") or 0
    created = data.get("cache_creation_input_tokens") or 0
    return Usage(
        prompt_tokens=(data.get("input_tokens") or 0) + cached + created,
        completion_tokens=data.get("output_tokens") or 0,
        cached_tokens=cached,
    )


def parse_response(data: dict) -> HubResponse:
    """Read a non-streamed Messages response."""
    response = HubResponse(
        finish_reason=_STOP_REASONS.get(data.get("stop_reason") or "", "stop"),
        usage=parse_usage(data.get("usage")),
    )
    for block in data.get("content") or []:
        kind = block.get("type")
        if kind == "text":
            response.text += block.get("text", "")
        elif kind == "thinking":
            response.reasoning += block.get("thinking", "")
        elif kind == "tool_use":
            response.tool_calls.append(
                ToolCall(block["id"], block["name"], json.dumps(block.get("input") or {}))
            )
    return response


class StreamDecoder:
    """Turn Messages SSE frames into hub events."""

    def __init__(self) -> None:
        self._tool: dict | None = None
        self._usage = Usage()
        self._finish = "stop"

    def feed(self, event: str | None, data: str) -> list[HubEvent]:
        payload = json.loads(data)
        kind = payload.get("type")
        if kind == "error":
            error = payload.get("error") or {}
            raise GatewayUpstreamError(502, error.get("message", "upstream error"))
        if kind == "message_start":
            self._usage = parse_usage(payload["message"].get("usage"))
            return []
        if kind == "content_block_start":
            block = payload["content_block"]
            if block.get("type") == "tool_use":
                self._tool = {"id": block["id"], "name": block["name"], "args": ""}
            return []
        if kind == "content_block_delta":
            delta = payload["delta"]
            delta_type = delta.get("type")
            if delta_type == "text_delta":
                return [TextDelta(delta["text"])]
            if delta_type == "thinking_delta":
                return [ReasoningDelta(delta["thinking"])]
            if delta_type == "input_json_delta" and self._tool is not None:
                self._tool["args"] += delta.get("partial_json", "")
            return []
        if kind == "content_block_stop" and self._tool is not None:
            tool, self._tool = self._tool, None
            return [ToolCall(tool["id"], tool["name"], tool["args"] or "{}")]
        if kind == "message_delta":
            reason = (payload.get("delta") or {}).get("stop_reason")
            if reason:
                self._finish = _STOP_REASONS.get(reason, "stop")
            usage = payload.get("usage") or {}
            if usage.get("output_tokens") is not None:
                self._usage.completion_tokens = usage["output_tokens"]
            if usage.get("input_tokens"):
                updated = parse_usage(usage)
                self._usage.prompt_tokens = updated.prompt_tokens
                self._usage.cached_tokens = updated.cached_tokens
        return []

    def close(self) -> list[HubEvent]:
        return [Finish(self._finish), self._usage]


# ---------------------------------------------------------------------------
# Hub results -> Anthropic responses
# ---------------------------------------------------------------------------


def _usage_body(usage: Usage) -> dict:
    return {
        "input_tokens": usage.prompt_tokens - usage.cached_tokens,
        "output_tokens": usage.completion_tokens,
        "cache_read_input_tokens": usage.cached_tokens,
    }


def _stop_reason(finish_reason: str, has_tool_calls: bool) -> str:
    return map_finish_reason_to_stop_reason(finish_reason, has_tool_calls) or "end_turn"


def render_response(response: HubResponse, model: str) -> dict:
    """Serialize a hub response as a Messages response."""
    content: list[dict] = []
    if response.reasoning:
        content.append(
            {"type": "thinking", "thinking": response.reasoning, "signature": ""}
        )
    if response.text:
        content.append({"type": "text", "text": response.text})
    for call in response.tool_calls:
        content.append(
            {
                "type": "tool_use",
                "id": call.id,
                "name": call.name,
                "input": parse_arguments(call.arguments),
            }
        )
    return {
        "id": f"msg_{uuid.uuid4().hex}",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": _stop_reason(response.finish_reason, bool(response.tool_calls)),
        "stop_sequence": None,
        "usage": _usage_body(response.usage),
    }


class StreamEncoder:
    """Render hub events as a Messages SSE stream."""

    def __init__(self, model: str) -> None:
        self.model = model
        self._index = -1
        self._open: str | None = None
        self._finish = "stop"
        self._tool_calls = False
        self._usage = Usage()

    def start(self) -> str:
        return format_sse_event(
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": f"msg_{uuid.uuid4().hex}",
                    "type": "message",
                    "role": "assistant",
                    "model": self.model,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 0, "output_tokens": 0},
                },
            },
        )

    def _close_block(self) -> str:
        if self._open is None:
            return ""
        self._open = None
        return format_sse_event(
            "content_block_stop", {"type": "content_block_stop", "index": self._index}
        )

    def _open_block(self, kind: str, block: dict) -> str:
        if self._open == kind:
            return ""
        out = self._close_block()
        self._index += 1
        self._open = kind
        return out + format_sse_event(
            "content_block_start",
            {"type": "content_block_start", "index": self._index, "content_block": block},
        )

    def _delta(self, delta: dict) -> str:
        return format_sse_event(
            "content_block_delta",
            {"type": "content_block_delta", "index": self._index, "delta": delta},
        )

    def encode(self, event: HubEvent) -> str:
        if isinstance(event, TextDelta):
            return self._open_block("text", {"type": "text", "text": ""}) + self._delta(
                {"type": "text_delta", "text": event.text}
            )
        if isinstance(event, ReasoningDelta):
            return self._open_block(
                "thinking", {"type": "thinking", "thinking": "", "signature": ""}
            ) + self._delta({"type": "thinking_delta", "thinking": event.text})
        if isinstance(event, ToolCall):
            self._tool_calls = True
            out = self._close_block()
            out += self._open_block(
                "tool_use",
                {"type": "tool_use", "id": event.id, "name": event.name, "input": {}},
            )
            out += self._delta(
                {"type": "input_json_delta", "partial_json": event.arguments}
            )
            return out + self._close_block()
        if isinstance(event, Finish):
            self._finish = event.reason
        else:
            self._usage = event
        return ""

    def close(self) -> str:
        return (
            self._close_block()
            + format_sse_event(
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {
                        "stop_reason": _stop_reason(self._finish, self._tool_calls),
                        "stop_sequence": None,
                    },
                    "usage": _usage_body(self._usage),
                },
            )
            + format_sse_event("message_stop", {"type": "message_stop"})
        )

    def error(self, status_code: int, message: str) -> str:
        return format_sse_event(
            "error",
            {"type": "error", "error": {"type": "api_error", "message": message}},
        )
