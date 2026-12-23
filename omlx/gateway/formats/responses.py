# SPDX-License-Identifier: Apache-2.0
"""OpenAI Responses API on both sides of the gateway."""

import json
import logging
import uuid

from ...api.responses_models import ResponseObject
from ...api.responses_utils import (
    build_function_call_output_item,
    build_message_output_item,
    build_reasoning_output_item,
    build_response_usage,
    format_sse_event,
)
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
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Inbound: Responses request -> hub request
# ---------------------------------------------------------------------------


def _content_parts(content: object) -> object:
    if isinstance(content, str):
        return content
    parts: list[dict] = []
    for part in content or []:
        kind = part.get("type")
        if kind in ("input_text", "output_text", "text"):
            parts.append({"type": "text", "text": part.get("text", "")})
        elif kind == "input_image" and part.get("image_url"):
            parts.append({"type": "image_url", "image_url": {"url": part["image_url"]}})
        elif kind == "input_file" and part.get("file_data"):
            parts.append(
                {
                    "type": "file",
                    "file": {
                        "filename": part.get("filename") or "file",
                        "file_data": part["file_data"],
                    },
                }
            )
        else:
            logger.debug("Dropping Responses %s content part during conversion", kind)
    if all(p["type"] == "text" for p in parts):
        return message_text(parts)
    return parts


def hub_request(body: dict) -> dict:
    """Convert a Responses API request to a hub request."""
    if body.get("previous_response_id"):
        raise ValueError(
            "previous_response_id needs a provider that serves the Responses API"
        )
    messages: list[dict] = []
    if body.get("instructions"):
        messages.append({"role": "system", "content": body["instructions"]})
    items = body.get("input") or []
    if isinstance(items, str):
        items = [{"role": "user", "content": items}]
    for item in items:
        kind = item.get("type", "message")
        if kind == "message":
            messages.append(
                {"role": item["role"], "content": _content_parts(item.get("content"))}
            )
        elif kind == "function_call":
            call = {
                "id": item["call_id"],
                "type": "function",
                "function": {"name": item["name"], "arguments": item.get("arguments", "")},
            }
            last = messages[-1] if messages else None
            if last and last["role"] == "assistant" and not last.get("content"):
                last.setdefault("tool_calls", []).append(call)
            else:
                messages.append({"role": "assistant", "content": None, "tool_calls": [call]})
        elif kind == "function_call_output":
            output = item.get("output")
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": item["call_id"],
                    "content": output if isinstance(output, str) else message_text(output),
                }
            )
        else:
            logger.debug("Dropping Responses %s input item during conversion", kind)
    hub: dict = {"messages": messages}
    for source, target in (
        ("max_output_tokens", "max_tokens"),
        ("temperature", "temperature"),
        ("top_p", "top_p"),
        ("parallel_tool_calls", "parallel_tool_calls"),
        ("user", "user"),
    ):
        if body.get(source) is not None:
            hub[target] = body[source]
    tools = [
        {
            "type": "function",
            "function": {
                key: tool[key]
                for key in ("name", "description", "parameters", "strict")
                if key in tool
            },
        }
        for tool in body.get("tools") or []
        if tool.get("type") == "function"
    ]
    if tools:
        hub["tools"] = tools
    choice = body.get("tool_choice")
    if isinstance(choice, dict) and choice.get("type") == "function":
        hub["tool_choice"] = {"type": "function", "function": {"name": choice["name"]}}
    elif isinstance(choice, str):
        hub["tool_choice"] = choice
    fmt = (body.get("text") or {}).get("format") or {}
    if fmt.get("type") == "json_schema":
        hub["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                key: fmt[key] for key in ("name", "schema", "strict") if key in fmt
            },
        }
    elif fmt.get("type") == "json_object":
        hub["response_format"] = {"type": "json_object"}
    effort = (body.get("reasoning") or {}).get("effort")
    if effort:
        hub["reasoning_effort"] = effort
    return hub


# ---------------------------------------------------------------------------
# Outbound: hub request -> Responses request
# ---------------------------------------------------------------------------


def _input_parts(content: object, role: str) -> list[dict]:
    text_type = "output_text" if role == "assistant" else "input_text"
    if isinstance(content, str):
        return [{"type": text_type, "text": content}]
    parts: list[dict] = []
    for part in content or []:
        kind = part.get("type")
        if kind == "text":
            parts.append({"type": text_type, "text": part.get("text", "")})
        elif kind == "image_url":
            parts.append({"type": "input_image", "image_url": part["image_url"]["url"]})
        elif kind == "image" and part.get("image"):
            parts.append({"type": "input_image", "image_url": part["image"]})
        elif kind == "file" and (part.get("file") or {}).get("file_data"):
            file = part["file"]
            parts.append(
                {
                    "type": "input_file",
                    "filename": file.get("filename") or "file",
                    "file_data": file["file_data"],
                }
            )
        else:
            raise ValueError(f"The Responses API does not accept {kind} content")
    return parts


def upstream_request(hub: dict, model: str, *, stream: bool) -> dict:
    """Build a Responses API body from a hub request."""
    instructions: list[str] = []
    items: list[dict] = []
    for message in hub["messages"]:
        role = message["role"]
        content = message.get("content")
        if role in ("system", "developer"):
            instructions.append(message_text(content))
        elif role == "tool":
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": message["tool_call_id"],
                    "output": message_text(content),
                }
            )
        else:
            if content:
                items.append({"role": role, "content": _input_parts(content, role)})
            for call in message.get("tool_calls") or []:
                items.append(
                    {
                        "type": "function_call",
                        "call_id": call["id"],
                        "name": call["function"]["name"],
                        "arguments": call["function"]["arguments"],
                    }
                )
    body: dict = {"model": model, "input": items, "stream": stream, "store": False}
    if instructions:
        body["instructions"] = "\n\n".join(i for i in instructions if i)
    max_tokens = hub.get("max_tokens") or hub.get("max_completion_tokens")
    if max_tokens:
        body["max_output_tokens"] = max_tokens
    for key in ("temperature", "top_p", "parallel_tool_calls", "user"):
        if hub.get(key) is not None:
            body[key] = hub[key]
    tools = [
        {"type": "function", **tool["function"]}
        for tool in hub.get("tools") or []
        if tool.get("type", "function") == "function"
    ]
    if tools:
        body["tools"] = tools
    choice = hub.get("tool_choice")
    if isinstance(choice, dict):
        body["tool_choice"] = {"type": "function", "name": choice["function"]["name"]}
    elif choice:
        body["tool_choice"] = choice
    fmt = hub.get("response_format")
    if isinstance(fmt, dict) and fmt.get("type") == "json_schema":
        body["text"] = {"format": {"type": "json_schema", **fmt["json_schema"]}}
    elif isinstance(fmt, dict) and fmt.get("type") == "json_object":
        body["text"] = {"format": {"type": "json_object"}}
    if isinstance(hub.get("reasoning_effort"), str):
        body["reasoning"] = {"effort": hub["reasoning_effort"]}
    return body


# ---------------------------------------------------------------------------
# Upstream responses -> hub
# ---------------------------------------------------------------------------


def parse_usage(data: dict | None) -> Usage:
    """Read a Responses usage object."""
    if not data:
        return Usage()
    return Usage(
        prompt_tokens=data.get("input_tokens") or 0,
        completion_tokens=data.get("output_tokens") or 0,
        cached_tokens=(data.get("input_tokens_details") or {}).get("cached_tokens")
        or 0,
        reasoning_tokens=(data.get("output_tokens_details") or {}).get(
            "reasoning_tokens"
        )
        or 0,
    )


def _finish_reason(data: dict, has_tool_calls: bool) -> str:
    if data.get("status") == "incomplete":
        reason = (data.get("incomplete_details") or {}).get("reason")
        return "content_filter" if reason == "content_filter" else "length"
    return "tool_calls" if has_tool_calls else "stop"


def parse_response(data: dict) -> HubResponse:
    """Read a non-streamed Responses API response."""
    response = HubResponse(usage=parse_usage(data.get("usage")))
    for item in data.get("output") or []:
        kind = item.get("type")
        if kind == "message":
            for part in item.get("content") or []:
                response.text += part.get("text") or part.get("refusal") or ""
        elif kind == "reasoning":
            response.reasoning += "".join(
                part.get("text", "") for part in item.get("summary") or []
            )
        elif kind == "function_call":
            response.tool_calls.append(
                ToolCall(item["call_id"], item["name"], item.get("arguments") or "{}")
            )
    response.finish_reason = _finish_reason(data, bool(response.tool_calls))
    return response


class StreamDecoder:
    """Turn Responses SSE frames into hub events."""

    def __init__(self) -> None:
        self._final: dict | None = None
        self._tool_calls = False

    def feed(self, event: str | None, data: str) -> list[HubEvent]:
        payload = json.loads(data)
        kind = payload.get("type") or event
        if kind == "response.output_text.delta":
            return [TextDelta(payload["delta"])]
        if kind in (
            "response.reasoning_summary_text.delta",
            "response.reasoning_text.delta",
        ):
            return [ReasoningDelta(payload["delta"])]
        if kind == "response.output_item.done":
            item = payload["item"]
            if item.get("type") == "function_call":
                self._tool_calls = True
                return [
                    ToolCall(item["call_id"], item["name"], item.get("arguments") or "{}")
                ]
            return []
        if kind in ("response.completed", "response.incomplete"):
            self._final = payload["response"]
            return []
        if kind in ("response.failed", "error"):
            error = (payload.get("response") or {}).get("error") or payload
            raise GatewayUpstreamError(502, error.get("message", "upstream error"))
        return []

    def close(self) -> list[HubEvent]:
        final = self._final or {}
        return [
            Finish(_finish_reason(final, self._tool_calls)),
            parse_usage(final.get("usage")),
        ]


# ---------------------------------------------------------------------------
# Hub results -> Responses API responses
# ---------------------------------------------------------------------------


def _response_object(
    model: str, response: HubResponse, *, response_id: str, created_at: int | None
) -> dict:
    output = []
    if response.reasoning:
        output.append(build_reasoning_output_item(response.reasoning))
    if response.text:
        output.append(build_message_output_item(response.text))
    for call in response.tool_calls:
        output.append(build_function_call_output_item(call.name, call.arguments, call.id))
    incomplete = response.finish_reason in ("length", "content_filter")
    fields: dict = {
        "id": response_id,
        "model": model,
        "status": "incomplete" if incomplete else "completed",
        "output": output,
        "usage": build_response_usage(
            response.usage.prompt_tokens,
            response.usage.completion_tokens,
            response.usage.reasoning_tokens,
            response.usage.cached_tokens,
        ),
    }
    if created_at is not None:
        fields["created_at"] = created_at
    if incomplete:
        reason = (
            "max_output_tokens" if response.finish_reason == "length" else "content_filter"
        )
        fields["incomplete_details"] = {"reason": reason}
    return ResponseObject(**fields).model_dump(exclude_none=True)


def render_response(response: HubResponse, model: str) -> dict:
    """Serialize a hub response as a Responses API response."""
    return _response_object(
        model, response, response_id=f"resp_{uuid.uuid4().hex}", created_at=None
    )


class StreamEncoder:
    """Render hub events as a Responses API SSE stream."""

    def __init__(self, model: str) -> None:
        self.model = model
        self._id = f"resp_{uuid.uuid4().hex}"
        self._created_at: int | None = None
        self._seq = 0
        self._output_index = -1
        self._open: str | None = None
        self._item_id = ""
        self._text = ""
        self._collected = HubResponse()

    def _event(self, kind: str, data: dict) -> str:
        payload = {"type": kind, **data, "sequence_number": self._seq}
        self._seq += 1
        return format_sse_event(kind, payload)

    def start(self) -> str:
        initial = ResponseObject(id=self._id, model=self.model, status="in_progress")
        self._created_at = initial.created_at
        data = initial.model_dump(exclude_none=True)
        return self._event("response.created", {"response": data}) + self._event(
            "response.in_progress", {"response": data}
        )

    def _close_item(self) -> str:
        if self._open is None:
            return ""
        kind, self._open = self._open, None
        base = {"item_id": self._item_id, "output_index": self._output_index}
        if kind == "message":
            part = {"type": "output_text", "text": self._text, "annotations": []}
            return (
                self._event(
                    "response.output_text.done",
                    {**base, "content_index": 0, "text": self._text},
                )
                + self._event("response.content_part.done", {**base, "content_index": 0, "part": part})
                + self._event(
                    "response.output_item.done",
                    {
                        "output_index": self._output_index,
                        "item": {
                            "type": "message",
                            "id": self._item_id,
                            "status": "completed",
                            "role": "assistant",
                            "content": [part],
                        },
                    },
                )
            )
        summary = {"type": "summary_text", "text": self._text}
        return (
            self._event(
                "response.reasoning_summary_text.done",
                {**base, "summary_index": 0, "text": self._text},
            )
            + self._event(
                "response.reasoning_summary_part.done",
                {**base, "summary_index": 0, "part": summary},
            )
            + self._event(
                "response.output_item.done",
                {
                    "output_index": self._output_index,
                    "item": {
                        "type": "reasoning",
                        "id": self._item_id,
                        "status": "completed",
                        "summary": [summary],
                    },
                },
            )
        )

    def _open_item(self, kind: str) -> str:
        if self._open == kind:
            return ""
        out = self._close_item()
        self._open = kind
        self._output_index += 1
        self._text = ""
        if kind == "message":
            self._item_id = f"msg_{uuid.uuid4().hex}"
            item = {
                "type": "message",
                "id": self._item_id,
                "status": "in_progress",
                "role": "assistant",
                "content": [],
            }
            part_event = self._event(
                "response.content_part.added",
                {
                    "item_id": self._item_id,
                    "output_index": self._output_index,
                    "content_index": 0,
                    "part": {"type": "output_text", "text": "", "annotations": []},
                },
            )
        else:
            self._item_id = f"rs_{uuid.uuid4().hex}"
            item = {
                "type": "reasoning",
                "id": self._item_id,
                "status": "in_progress",
                "summary": [],
            }
            part_event = self._event(
                "response.reasoning_summary_part.added",
                {
                    "item_id": self._item_id,
                    "output_index": self._output_index,
                    "summary_index": 0,
                    "part": {"type": "summary_text", "text": ""},
                },
            )
        added = self._event(
            "response.output_item.added", {"output_index": self._output_index, "item": item}
        )
        return out + added + part_event

    def encode(self, event: HubEvent) -> str:
        if isinstance(event, TextDelta):
            self._collected.text += event.text
            out = self._open_item("message")
            self._text += event.text
            return out + self._event(
                "response.output_text.delta",
                {
                    "item_id": self._item_id,
                    "output_index": self._output_index,
                    "content_index": 0,
                    "delta": event.text,
                },
            )
        if isinstance(event, ReasoningDelta):
            self._collected.reasoning += event.text
            out = self._open_item("reasoning")
            self._text += event.text
            return out + self._event(
                "response.reasoning_summary_text.delta",
                {
                    "item_id": self._item_id,
                    "output_index": self._output_index,
                    "summary_index": 0,
                    "delta": event.text,
                },
            )
        if isinstance(event, ToolCall):
            self._collected.tool_calls.append(event)
            out = self._close_item()
            self._output_index += 1
            item = build_function_call_output_item(
                event.name, event.arguments, event.id
            ).model_dump(exclude_none=True)
            return (
                out
                + self._event(
                    "response.output_item.added",
                    {"output_index": self._output_index, "item": {**item, "status": "in_progress"}},
                )
                + self._event(
                    "response.function_call_arguments.done",
                    {
                        "item_id": item["id"],
                        "output_index": self._output_index,
                        "arguments": event.arguments,
                    },
                )
                + self._event(
                    "response.output_item.done",
                    {"output_index": self._output_index, "item": item},
                )
            )
        if isinstance(event, Finish):
            self._collected.finish_reason = event.reason
        else:
            self._collected.usage = event
        return ""

    def close(self) -> str:
        data = _response_object(
            self.model,
            self._collected,
            response_id=self._id,
            created_at=self._created_at,
        )
        kind = (
            "response.incomplete" if data["status"] == "incomplete" else "response.completed"
        )
        return self._close_item() + self._event(kind, {"response": data})

    def error(self, status_code: int, message: str) -> str:
        return self._event(
            "error", {"code": str(status_code), "message": message, "param": None}
        )
