# SPDX-License-Identifier: Apache-2.0
"""Translate between Gemini wire payloads and the shared inference models."""

import json

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError
from pydantic import JsonValue

from ..exceptions import InvalidRequestError
from .embedding_models import EmbeddingInputItem
from .embedding_utils import normalize_input
from .gemini_models import Content, GenerateContentRequest, Part
from .openai_models import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    Message,
    StreamOptions,
    StructuredOutputOptions,
    ToolDefinition,
    Usage,
)

_JsonObject = dict[str, JsonValue]
_LENGTHS = frozenset(
    {"minLength", "maxLength", "minItems", "maxItems", "minProperties", "maxProperties"}
)
_SCHEMA_MAPS = frozenset({"properties", "$defs"})
_SCHEMA_ARRAYS = frozenset({"anyOf", "prefixItems"})
_SCHEMA_CHILDREN = frozenset({"items", "additionalProperties"})
_SCHEMA_FIELDS = (
    _LENGTHS
    | _SCHEMA_MAPS
    | _SCHEMA_ARRAYS
    | _SCHEMA_CHILDREN
    | {
        "$id",
        "$ref",
        "$schema",
        "type",
        "title",
        "description",
        "enum",
        "const",
        "default",
        "examples",
        "format",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "pattern",
        "required",
        "propertyOrdering",
    }
)
_GEMINI_TYPES = {
    "STRING": "string",
    "NUMBER": "number",
    "INTEGER": "integer",
    "BOOLEAN": "boolean",
    "ARRAY": "array",
    "OBJECT": "object",
    "NULL": "null",
}


def _normalize_schema(
    value: JsonValue, *, legacy: bool, constrained: bool
) -> JsonValue:
    if not isinstance(value, dict):
        return value
    schema: _JsonObject = {}
    for key, node in value.items():
        if key == "propertyOrdering" or (legacy and key in {"nullable", "example"}):
            continue
        if constrained and key not in _SCHEMA_FIELDS:
            raise ValueError(f"Unsupported response schema keyword: {key}")
        if key == "$ref" and isinstance(node, str) and not node.startswith("#"):
            raise ValueError("Only local schema references are supported")
        if key in _SCHEMA_MAPS and isinstance(node, dict):
            node = {
                name: _normalize_schema(child, legacy=legacy, constrained=constrained)
                for name, child in node.items()
            }
        elif key in _SCHEMA_ARRAYS and isinstance(node, list):
            node = [
                _normalize_schema(child, legacy=legacy, constrained=constrained)
                for child in node
            ]
        elif key in _SCHEMA_CHILDREN:
            node = _normalize_schema(node, legacy=legacy, constrained=constrained)
        elif legacy and key == "type" and isinstance(node, str):
            node = _GEMINI_TYPES.get(node, node)
        elif legacy and key in _LENGTHS and isinstance(node, str):
            node = int(node)
        schema[key] = node
    if "propertyOrdering" in value:
        order = value["propertyOrdering"]
        properties = schema.get("properties")
        if (
            not isinstance(order, list)
            or not isinstance(properties, dict)
            or any(
                not isinstance(name, str) or name not in properties for name in order
            )
        ):
            raise ValueError("propertyOrdering must name properties in the schema")
        schema["properties"] = {
            **{name: properties[name] for name in order if isinstance(name, str)},
            **{name: child for name, child in properties.items() if name not in order},
        }
    if (
        constrained
        and ("pattern" in schema or "format" in schema)
        and {"minLength", "maxLength"} & schema.keys()
    ):
        raise ValueError(
            "Combining pattern or format with length bounds is unsupported"
        )
    if legacy:
        nullable = value.get("nullable", False)
        if not isinstance(nullable, bool):
            raise ValueError("Schema nullable must be a boolean")
        if nullable:
            schema = {"anyOf": [schema, {"type": "null"}]}
    return schema


def _schema(
    value: _JsonObject, *, legacy: bool, constrained: bool = False
) -> _JsonObject:
    schema = _normalize_schema(value, legacy=legacy, constrained=constrained)
    assert isinstance(schema, dict)
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError as exc:
        raise ValueError(f"Invalid schema: {exc.message}") from exc
    return schema


def json_output_options(
    schema: _JsonObject | None, *, legacy: bool = False
) -> StructuredOutputOptions:
    """Validate a request schema and require decoder-level enforcement."""
    return StructuredOutputOptions(
        json=_schema(schema or {}, legacy=legacy, constrained=True)
    )


def _inline_part(part: Part) -> dict:
    blob = part.inline_data
    assert blob is not None
    kind, subtype = blob.mime_type.split("/", 1)
    url = f"data:{blob.mime_type};base64,{blob.data}"
    if kind == "image":
        return {"type": "image_url", "image_url": {"url": url}}
    return {"type": "input_audio", "input_audio": {"data": url, "format": subtype}}


def _chat_messages(request: GenerateContentRequest) -> list[Message]:
    messages: list[Message] = []
    if request.system_instruction is not None:
        parts = request.system_instruction.parts
        if any(part.text is None or part.thought for part in parts):
            raise ValueError("systemInstruction supports only plain text")
        messages.append(
            Message(role="system", content="\n".join(part.text or "" for part in parts))
        )

    used_ids = {
        part.function_call.id
        for turn in request.contents
        for part in turn.parts
        if part.function_call is not None and part.function_call.id is not None
    }
    seen_ids: set[str] = set()
    pending: dict[str, str] = {}
    call_number = 0
    for turn in request.contents:
        role = "assistant" if turn.role == "model" else "user"
        content: list[dict] = []
        thoughts: list[str] = []
        calls: list[dict] = []
        if pending and role == "assistant":
            raise ValueError(
                "A model turn cannot precede its pending function responses"
            )
        for part in turn.parts:
            if part.function_response is not None:
                response = part.function_response
                if role != "user" or content:
                    raise ValueError(
                        "Function responses must come before user text and media"
                    )
                call_id = response.id or next(
                    (key for key, name in pending.items() if name == response.name), ""
                )
                if pending.get(call_id) != response.name:
                    raise ValueError(
                        f"No pending function call matches response for {response.name!r}"
                    )
                del pending[call_id]
                messages.append(
                    Message(
                        role="tool",
                        tool_call_id=call_id,
                        name=response.name,
                        content=json.dumps(response.response, ensure_ascii=False),
                    )
                )
            elif turn.role == "function":
                raise ValueError("A function turn may contain only function responses")
            elif part.function_call is not None:
                if role != "assistant":
                    raise ValueError("Function calls require role model")
                call = part.function_call
                call_id = call.id
                if call_id is None:
                    call_id = f"call_gemini_{call_number}"
                    while call_id in used_ids:
                        call_number += 1
                        call_id = f"call_gemini_{call_number}"
                    call_number += 1
                if call_id in seen_ids:
                    raise ValueError("Duplicate function call ID")
                seen_ids.add(call_id)
                pending[call_id] = call.name
                calls.append(
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": call.name, "arguments": call.args},
                    }
                )
            else:
                if role == "user" and pending:
                    raise ValueError(
                        "All pending function calls must have responses before user text or media"
                    )
                if part.thought:
                    if role != "assistant":
                        raise ValueError("Thought parts require role model")
                    thoughts.append(part.text or "")
                elif part.text is not None:
                    content.append({"type": "text", "text": part.text})
                else:
                    content.append(_inline_part(part))
        if content or calls or thoughts:
            plain_text = all(part["type"] == "text" for part in content)
            messages.append(
                Message(
                    role=role,
                    content=(
                        (
                            "\n".join(part["text"] for part in content)
                            if plain_text
                            else content
                        )
                        if content
                        else None
                    ),
                    reasoning_content="\n".join(thoughts) if thoughts else None,
                    tool_calls=calls or None,
                )
            )
    return messages


def _tool_definitions(request: GenerateContentRequest) -> list[ToolDefinition]:
    tools: dict[str, ToolDefinition] = {}
    for group in request.tools:
        for declaration in group.function_declarations:
            if declaration.name in tools:
                raise ValueError(f"Duplicate function declaration: {declaration.name}")
            function: _JsonObject = {"name": declaration.name}
            if declaration.description is not None:
                function["description"] = declaration.description
            if declaration.parameters is not None:
                parameters = _schema(declaration.parameters, legacy=True)
            elif declaration.parameters_json_schema is not None:
                parameters = _schema(declaration.parameters_json_schema, legacy=False)
            else:
                parameters = {"type": "object", "properties": {}}
            if parameters.get("type", "object") != "object":
                raise ValueError("Function parameters must describe an object")
            function["parameters"] = parameters
            tools[declaration.name] = ToolDefinition(function=function)
    return list(tools.values())


def to_chat_request(
    model: str, request: GenerateContentRequest
) -> ChatCompletionRequest:
    """Convert a Gemini request to the shared generation input."""
    config = request.generation_config
    structured_outputs = None
    if config.response_format is not None:
        text = config.response_format.text
        if text.mime_type == "APPLICATION_JSON":
            structured_outputs = json_output_options(text.json_schema)
    elif config.response_mime_type == "application/json":
        if config.response_schema is not None:
            structured_outputs = json_output_options(
                config.response_schema, legacy=True
            )
        else:
            structured_outputs = json_output_options(config.response_json_schema)
    thinking = config.thinking_config
    level = thinking.thinking_level
    return ChatCompletionRequest(
        model=model,
        messages=_chat_messages(request),
        tools=_tool_definitions(request) or None,
        tool_choice=(
            "none"
            if request.tool_config.function_calling_config.mode == "NONE"
            else None
        ),
        max_tokens=config.max_output_tokens,
        temperature=config.temperature,
        top_p=config.top_p,
        top_k=config.top_k,
        presence_penalty=config.presence_penalty,
        frequency_penalty=config.frequency_penalty,
        # Gemini uses signed int32; the MLX sampler accepts unsigned seeds only.
        seed=config.seed % (2**32) if config.seed is not None else None,
        stop=config.stop_sequences,
        structured_outputs=structured_outputs,
        stream_options=StreamOptions(include_usage=True),
        thinking_budget=thinking.thinking_budget,
        enable_thinking=False if thinking.thinking_budget == 0 else None,
        reasoning_effort=(
            level.lower()
            if level not in (None, "THINKING_LEVEL_UNSPECIFIED")
            and thinking.thinking_budget != 0
            else None
        ),
    )


def embed_item(content: Content) -> str | EmbeddingInputItem:
    """Translate all parts of a single Content into exactly one embedding item."""
    parts = []
    for part in content.parts:
        if part.thought:
            raise ValueError("Embedding input does not support thoughts")
        if part.text is not None:
            parts.append({"type": "text", "text": part.text})
        elif part.inline_data is not None:
            parts.append(_inline_part(part))
        else:
            raise ValueError("Embedding input supports only text and inline media")
    try:
        (item,) = normalize_input(parts)
    except InvalidRequestError as exc:
        raise ValueError(str(exc)) from exc
    assert isinstance(item, dict)
    if item.keys() == {"text"}:
        return item["text"]
    return EmbeddingInputItem.model_validate(item)


def _usage(usage: Usage) -> dict[str, int]:
    details = usage.completion_tokens_details
    thoughts = details.reasoning_tokens if details is not None else 0
    metadata = {
        "promptTokenCount": usage.prompt_tokens,
        "candidatesTokenCount": usage.completion_tokens - thoughts,
        "totalTokenCount": usage.total_tokens,
    }
    if thoughts:
        metadata["thoughtsTokenCount"] = thoughts
    prompt_details = usage.prompt_tokens_details
    if prompt_details is not None and prompt_details.cached_tokens:
        metadata["cachedContentTokenCount"] = prompt_details.cached_tokens
    return metadata


def _finish(reason: str) -> str:
    return {"stop": "STOP", "tool_calls": "STOP", "length": "MAX_TOKENS"}.get(
        reason, "OTHER"
    )


def _text_parts(
    content: str | None, reasoning: str | None, include_thoughts: bool
) -> list[dict]:
    parts = []
    if reasoning and include_thoughts:
        parts.append({"thought": True, "text": reasoning})
    if content:
        parts.append({"text": content})
    return parts


def _function_part(call_id: str, name: str, arguments: str) -> dict:
    args = json.loads(arguments)
    if not isinstance(args, dict):
        raise ValueError("Tool arguments must be a JSON object")
    return {"functionCall": {"id": call_id, "name": name, "args": args}}


def _candidate(index: int, parts: list[dict], finish_reason: str | None) -> dict:
    candidate: dict = {"index": index}
    if parts:
        candidate["content"] = {"role": "model", "parts": parts}
    if finish_reason is not None:
        candidate["finishReason"] = _finish(finish_reason)
    return candidate


def generate_response(
    model: str, response: ChatCompletionResponse, *, include_thoughts: bool = False
) -> dict:
    """Serialize a shared generation response as a Gemini response."""
    candidates = []
    for choice in response.choices:
        message = choice.message
        parts = _text_parts(
            message.content, message.reasoning_content, include_thoughts
        )
        parts.extend(
            _function_part(call.id, call.function.name, call.function.arguments)
            for call in message.tool_calls or []
        )
        candidates.append(_candidate(choice.index, parts, choice.finish_reason))
    return {
        "modelVersion": model,
        "responseId": response.id,
        "candidates": candidates,
        "usageMetadata": _usage(response.usage),
    }


def generate_chunk(
    model: str, chunk: ChatCompletionChunk, *, include_thoughts: bool = False
) -> dict | None:
    """Serialize a typed shared stream chunk, omitting role-only or hidden deltas."""
    candidates = []
    for choice in chunk.choices:
        delta = choice.delta
        parts = _text_parts(delta.content, delta.reasoning_content, include_thoughts)
        # The shared chat stream emits complete, validated calls, not argument deltas.
        parts.extend(
            _function_part(
                call["id"], call["function"]["name"], call["function"]["arguments"]
            )
            for call in delta.tool_calls or []
        )
        if parts or choice.finish_reason is not None:
            candidates.append(_candidate(choice.index, parts, choice.finish_reason))
    if not candidates and chunk.usage is None:
        return None
    payload: dict = {"modelVersion": model, "responseId": chunk.id}
    if candidates:
        payload["candidates"] = candidates
    if chunk.usage is not None:
        payload["usageMetadata"] = _usage(chunk.usage)
    return payload
