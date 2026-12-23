# SPDX-License-Identifier: Apache-2.0
"""Gemini generateContent as a gateway upstream.

Gemini requests that arrive at this server are converted by the existing
Gemini routes, so only the upstream direction lives here.
"""

import json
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
    message_text,
    parse_arguments,
    split_data_url,
)

_FILTERED = {"SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII"}


def _inline(url: str) -> dict:
    data = split_data_url(url)
    if data is None:
        raise ValueError("Gemini providers accept only inline (data URL) media")
    media_type, payload = data
    return {"inlineData": {"mimeType": media_type, "data": payload}}


def _user_parts(content: object) -> list[dict]:
    if isinstance(content, str):
        return [{"text": content}]
    parts: list[dict] = []
    for part in content or []:
        kind = part.get("type")
        if kind == "text":
            parts.append({"text": part.get("text", "")})
        elif kind == "image_url":
            parts.append(_inline(part["image_url"]["url"]))
        elif kind == "image" and part.get("image"):
            parts.append(_inline(part["image"]))
        elif kind == "input_audio":
            audio = part["input_audio"]
            parts.append(
                {
                    "inlineData": {
                        "mimeType": f"audio/{audio.get('format', 'wav')}",
                        "data": audio["data"],
                    }
                }
            )
        elif kind == "file" and (part.get("file") or {}).get("file_data"):
            parts.append(_inline(part["file"]["file_data"]))
        else:
            raise ValueError(f"Gemini providers do not accept {kind} content")
    return parts


def _append(contents: list[dict], role: str, parts: list[dict]) -> None:
    if not parts:
        return
    if contents and contents[-1]["role"] == role:
        contents[-1]["parts"].extend(parts)
    else:
        contents.append({"role": role, "parts": parts})


def upstream_request(hub: dict) -> dict:
    """Build a generateContent body from a hub request (model goes in the URL)."""
    system: list[str] = []
    contents: list[dict] = []
    call_names: dict[str, str] = {}
    for message in hub["messages"]:
        role = message["role"]
        content = message.get("content")
        if role in ("system", "developer"):
            system.append(message_text(content))
        elif role == "assistant":
            parts: list[dict] = []
            text = message_text(content)
            if text:
                parts.append({"text": text})
            for call in message.get("tool_calls") or []:
                name = call["function"]["name"]
                call_names[call["id"]] = name
                # Gemini 3 rejects history calls without a thought signature;
                # this documented placeholder marks calls from another model.
                parts.append(
                    {
                        "functionCall": {
                            "name": name,
                            "args": parse_arguments(call["function"]["arguments"]),
                        },
                        "thoughtSignature": "skip_thought_signature_validator",
                    }
                )
            _append(contents, "model", parts)
        elif role == "tool":
            _append(
                contents,
                "user",
                [
                    {
                        "functionResponse": {
                            "name": call_names.get(message["tool_call_id"], "tool"),
                            "response": {"content": message_text(content)},
                        }
                    }
                ],
            )
        else:
            _append(contents, "user", _user_parts(content))
    body: dict = {"contents": contents}
    if system:
        body["systemInstruction"] = {"parts": [{"text": "\n\n".join(system)}]}
    config: dict = {}
    for source, target in (
        ("temperature", "temperature"),
        ("top_p", "topP"),
        ("top_k", "topK"),
        ("presence_penalty", "presencePenalty"),
        ("frequency_penalty", "frequencyPenalty"),
        ("seed", "seed"),
    ):
        if hub.get(source) is not None:
            config[target] = hub[source]
    max_tokens = hub.get("max_tokens") or hub.get("max_completion_tokens")
    if max_tokens:
        config["maxOutputTokens"] = max_tokens
    stop = hub.get("stop")
    if stop:
        config["stopSequences"] = [stop] if isinstance(stop, str) else stop
    fmt = hub.get("response_format")
    schema = (hub.get("structured_outputs") or {}).get("json")
    if isinstance(fmt, dict) and fmt.get("type") == "json_schema":
        schema = fmt["json_schema"].get("schema")
    if isinstance(schema, str):
        schema = json.loads(schema)
    if schema is not None or (isinstance(fmt, dict) and fmt.get("type") == "json_object"):
        config["responseMimeType"] = "application/json"
        if schema is not None:
            config["responseJsonSchema"] = schema
    thinking: dict = {}
    if hub.get("thinking_budget") is not None:
        thinking["thinkingBudget"] = hub["thinking_budget"]
    elif isinstance(hub.get("reasoning_effort"), str):
        thinking["thinkingLevel"] = hub["reasoning_effort"]
    if thinking:
        thinking["includeThoughts"] = True
        config["thinkingConfig"] = thinking
    if config:
        body["generationConfig"] = config
    declarations = [
        {
            "name": tool["function"]["name"],
            "description": tool["function"].get("description", ""),
            "parametersJsonSchema": tool["function"].get("parameters")
            or {"type": "object", "properties": {}},
        }
        for tool in hub.get("tools") or []
        if tool.get("type", "function") == "function"
    ]
    if declarations:
        body["tools"] = [{"functionDeclarations": declarations}]
    choice = hub.get("tool_choice")
    if isinstance(choice, dict):
        body["toolConfig"] = {
            "functionCallingConfig": {
                "mode": "ANY",
                "allowedFunctionNames": [choice["function"]["name"]],
            }
        }
    elif choice in ("none", "required"):
        mode = "NONE" if choice == "none" else "ANY"
        body["toolConfig"] = {"functionCallingConfig": {"mode": mode}}
    return body


def parse_usage(data: dict | None) -> Usage:
    """Read a Gemini usageMetadata object."""
    if not data:
        return Usage()
    thoughts = data.get("thoughtsTokenCount") or 0
    return Usage(
        prompt_tokens=data.get("promptTokenCount") or 0,
        completion_tokens=(data.get("candidatesTokenCount") or 0) + thoughts,
        cached_tokens=data.get("cachedContentTokenCount") or 0,
        reasoning_tokens=thoughts,
    )


def _finish_reason(reason: str | None, has_tool_calls: bool) -> str | None:
    if reason is None:
        return None
    if reason == "MAX_TOKENS":
        return "length"
    if reason in _FILTERED:
        return "content_filter"
    return "tool_calls" if has_tool_calls else "stop"


def _part_events(part: dict) -> list[HubEvent]:
    call = part.get("functionCall")
    if call is not None:
        return [
            ToolCall(
                id=call.get("id") or f"call_{uuid.uuid4().hex[:24]}",
                name=call["name"],
                arguments=json.dumps(call.get("args") or {}),
            )
        ]
    text = part.get("text")
    if not text:
        return []
    return [ReasoningDelta(text) if part.get("thought") else TextDelta(text)]


def _candidate(data: dict) -> dict:
    if "error" in data:
        error = data["error"]
        raise GatewayUpstreamError(error.get("code") or 502, error.get("message", ""))
    candidates = data.get("candidates") or []
    return candidates[0] if candidates else {}


def parse_response(data: dict) -> HubResponse:
    """Read a non-streamed generateContent response."""
    candidate = _candidate(data)
    response = HubResponse(usage=parse_usage(data.get("usageMetadata")))
    for part in (candidate.get("content") or {}).get("parts") or []:
        for event in _part_events(part):
            if isinstance(event, ToolCall):
                response.tool_calls.append(event)
            elif isinstance(event, ReasoningDelta):
                response.reasoning += event.text
            else:
                response.text += event.text
    response.finish_reason = (
        _finish_reason(candidate.get("finishReason"), bool(response.tool_calls))
        or "stop"
    )
    return response


class StreamDecoder:
    """Turn streamGenerateContent (alt=sse) frames into hub events."""

    def __init__(self) -> None:
        self._usage = Usage()
        self._reason: str | None = None
        self._tool_calls = False

    def feed(self, event: str | None, data: str) -> list[HubEvent]:
        chunk = json.loads(data)
        candidate = _candidate(chunk)
        if chunk.get("usageMetadata"):
            self._usage = parse_usage(chunk["usageMetadata"])
        if candidate.get("finishReason"):
            self._reason = candidate["finishReason"]
        events: list[HubEvent] = []
        for part in (candidate.get("content") or {}).get("parts") or []:
            events.extend(_part_events(part))
        self._tool_calls = self._tool_calls or any(
            isinstance(e, ToolCall) for e in events
        )
        return events

    def close(self) -> list[HubEvent]:
        reason = _finish_reason(self._reason, self._tool_calls) or "stop"
        return [Finish(reason), self._usage]
