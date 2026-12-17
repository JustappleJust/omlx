# SPDX-License-Identifier: Apache-2.0
"""Stateless request and response adapters for Gemini Interactions."""

import json
from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    field_validator,
    model_validator,
)

from .gemini_models import InlineData
from .gemini_utils import json_output_options
from .openai_models import (
    ChatCompletionRequest,
    ContentPart,
    ImageURL,
    InputAudio,
    Message,
    ToolDefinition,
)

_NonEmpty = Annotated[str, Field(min_length=1)]


class _InteractionModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class _Text(_InteractionModel):
    type: Literal["text"]
    text: str


class _Media(_InteractionModel):
    type: Literal["image", "audio"]
    mime_type: str
    data: str

    @model_validator(mode="after")
    def check_media(self) -> "_Media":
        if not self.mime_type.startswith(f"{self.type}/"):
            raise ValueError(f"mime_type must match the {self.type} content type")
        InlineData.model_validate({"mimeType": self.mime_type, "data": self.data})
        return self


_Content = Annotated[_Text | _Media, Field(discriminator="type")]


class _Turn(_InteractionModel):
    type: Literal["user_input", "model_output"]
    content: Annotated[list[_Content], Field(min_length=1)]


class _SystemInput(_InteractionModel):
    type: Literal["system_input"]
    content: Annotated[list[_Text], Field(min_length=1)]


class _Thought(_InteractionModel):
    type: Literal["thought"]
    summary: list[_Text] = Field(default_factory=list)


class _FunctionCall(_InteractionModel):
    type: Literal["function_call"]
    id: _NonEmpty
    name: _NonEmpty
    arguments: dict[str, object]


class _FunctionResult(_InteractionModel):
    type: Literal["function_result"]
    call_id: _NonEmpty
    name: _NonEmpty | None = None
    result: str | dict[str, object] | list[_Text]
    is_error: bool = False


_InputItem = Annotated[
    _Text | _Media | _Turn | _SystemInput | _Thought | _FunctionCall | _FunctionResult,
    Field(discriminator="type"),
]


class _Function(_InteractionModel):
    type: Literal["function"]
    name: _NonEmpty
    description: str | None = None
    parameters: dict[str, object] = Field(default_factory=dict)
    defer_loading: Literal[False] = False


class _AllowedTools(_InteractionModel):
    mode: Literal["auto", "none"]


class _ToolChoice(_InteractionModel):
    allowed_tools: _AllowedTools


class _GenerationConfig(_InteractionModel):
    seed: int | None = None
    stop_sequences: list[str] | None = None
    temperature: Annotated[float, Field(ge=0)] | None = None
    top_p: Annotated[float, Field(ge=0, le=1)] | None = None
    top_k: Annotated[int, Field(ge=1)] | None = None
    max_output_tokens: Annotated[int, Field(gt=0)] | None = None
    tool_choice: Literal["auto", "none"] | _ToolChoice | None = None
    thinking_level: Literal["minimal", "low", "medium", "high", "xhigh"] | None = None
    thinking_summaries: Literal["auto", "none"] | None = None
    stream_function_call_arguments: Literal[False] = False


class _TextResponseFormat(_InteractionModel):
    type: Literal["text"]
    mime_type: Literal["text/plain", "application/json"] = "text/plain"
    json_schema: dict[str, JsonValue] | None = Field(default=None, alias="schema")

    @model_validator(mode="after")
    def check_schema(self) -> "_TextResponseFormat":
        if self.json_schema is not None and self.mime_type != "application/json":
            raise ValueError(
                "response_format.schema requires mime_type application/json"
            )
        return self


class InteractionRequest(_InteractionModel):
    """A foreground interaction whose context is supplied by the client."""

    model: _NonEmpty
    input: _NonEmpty | _Content | Annotated[list[_InputItem], Field(min_length=1)]
    stream: bool = False
    store: bool = False
    background: bool = False
    system_instruction: str | None = None
    tools: list[_Function] | None = None
    generation_config: _GenerationConfig = Field(default_factory=_GenerationConfig)
    response_format: (
        _TextResponseFormat
        | Annotated[list[_TextResponseFormat], Field(min_length=1, max_length=1)]
        | None
    ) = None

    @field_validator("store", "background")
    @classmethod
    def require_foreground_stateless(cls, value: bool) -> bool:
        if value:
            raise ValueError("only foreground, stateless interactions are supported")
        return value

    @property
    def include_thoughts(self) -> bool:
        """Whether to include the local model's thought text in the response."""
        return self.generation_config.thinking_summaries == "auto"


def _content_parts(blocks: list[_Content]) -> list[ContentPart]:
    parts: list[ContentPart] = []
    for block in blocks:
        if isinstance(block, _Text):
            parts.append(ContentPart(type="text", text=block.text))
            continue
        if block.type == "audio":
            audio_format = block.mime_type.split("/", 1)[1]
            parts.append(
                ContentPart(
                    type="input_audio",
                    input_audio=InputAudio(data=block.data, format=audio_format),
                )
            )
            continue
        media = ImageURL(url=f"data:{block.mime_type};base64,{block.data}")
        parts.append(ContentPart(type="image_url", image_url=media))
    return parts


def _history(items: list[_InputItem]) -> list[Message]:
    messages: list[Message] = []
    calls: dict[str, str] = {}
    pending: set[str] = set()
    for item in items:
        if isinstance(item, (_Text, _Media)):
            raise ValueError(
                "input must not mix content blocks with conversation steps"
            )
        if isinstance(item, _FunctionResult):
            name = calls.get(item.call_id)
            if item.call_id not in pending or (
                item.name is not None and item.name != name
            ):
                raise ValueError(
                    "function_result must match a pending function_call in input"
                )
            pending.remove(item.call_id)
            result = item.result
            if isinstance(result, list):
                result = "\n".join(block.text for block in result)
            if item.is_error:
                result = {"error": result}
            messages.append(
                Message(
                    role="tool",
                    name=name,
                    tool_call_id=item.call_id,
                    content=result if isinstance(result, str) else json.dumps(result),
                )
            )
            continue
        if pending and not isinstance(item, _FunctionCall):
            raise ValueError("all function_call steps must receive a function_result")
        if isinstance(item, _SystemInput):
            messages.append(
                Message(role="system", content="\n".join(b.text for b in item.content))
            )
            continue
        if isinstance(item, _Turn) and item.type == "user_input":
            messages.append(Message(role="user", content=_content_parts(item.content)))
            continue
        if not messages or messages[-1].role != "assistant":
            messages.append(Message(role="assistant"))
        assistant = messages[-1]
        if isinstance(item, _FunctionCall):
            if item.id in calls:
                raise ValueError("function_call IDs must be unique in input")
            if pending and assistant.tool_calls is None:
                raise ValueError(
                    "function_call steps must precede their function_result steps"
                )
            calls[item.id] = item.name
            pending.add(item.id)
            if assistant.tool_calls is None:
                assistant.tool_calls = []
            assistant.tool_calls.append(
                {
                    "id": item.id,
                    "type": "function",
                    "function": {
                        "name": item.name,
                        "arguments": json.dumps(item.arguments),
                    },
                }
            )
        elif isinstance(item, _Thought):
            assistant.reasoning_content = (assistant.reasoning_content or "") + "".join(
                block.text for block in item.summary
            )
        else:
            parts = _content_parts(item.content)
            assistant.content = (
                [*assistant.content, *parts]
                if isinstance(assistant.content, list)
                else parts
            )
    if pending:
        raise ValueError("all function_call steps must receive a function_result")
    return messages


def interaction_chat_request(request: InteractionRequest) -> ChatCompletionRequest:
    """Translate a validated interaction to the local chat request format."""
    value = request.input
    if isinstance(value, str):
        messages = [Message(role="user", content=value)]
    elif isinstance(value, (_Text, _Media)):
        messages = [Message(role="user", content=_content_parts([value]))]
    else:
        blocks = [item for item in value if isinstance(item, (_Text, _Media))]
        if len(blocks) == len(value):
            messages = [Message(role="user", content=_content_parts(blocks))]
        else:
            messages = _history(value)
    if request.system_instruction is not None:
        messages.insert(0, Message(role="system", content=request.system_instruction))

    output = request.response_format
    if isinstance(output, list):
        output = output[0]
    structured_outputs = (
        json_output_options(output.json_schema)
        if output is not None and output.mime_type == "application/json"
        else None
    )
    config = request.generation_config
    tool_choice = config.tool_choice
    if isinstance(tool_choice, _ToolChoice):
        tool_choice = tool_choice.allowed_tools.mode
    return ChatCompletionRequest(
        model=request.model.removeprefix("models/"),
        messages=messages,
        stream=request.stream,
        tools=(
            [
                ToolDefinition(
                    function=tool.model_dump(
                        exclude={"type", "defer_loading"},
                        exclude_none=True,
                    )
                )
                for tool in request.tools
            ]
            if request.tools
            else None
        ),
        tool_choice=tool_choice,
        structured_outputs=structured_outputs,
        seed=config.seed,
        stop=config.stop_sequences,
        temperature=config.temperature,
        top_p=config.top_p,
        top_k=config.top_k,
        max_tokens=config.max_output_tokens,
        enable_thinking=(
            (config.thinking_level != "minimal") if config.thinking_level else None
        ),
        reasoning_effort=(
            None if config.thinking_level == "minimal" else config.thinking_level
        ),
    )


_USAGE_FIELDS = {
    "promptTokenCount": "total_input_tokens",
    "candidatesTokenCount": "total_output_tokens",
    "cachedContentTokenCount": "total_cached_tokens",
    "thoughtsTokenCount": "total_thought_tokens",
    "toolUsePromptTokenCount": "total_tool_use_tokens",
    "totalTokenCount": "total_tokens",
}
_USAGE_BREAKDOWNS = {
    "promptTokensDetails": "input_tokens_by_modality",
    "candidatesTokensDetails": "output_tokens_by_modality",
    "cacheTokensDetails": "cached_tokens_by_modality",
    "toolUsePromptTokensDetails": "tool_use_tokens_by_modality",
}


def _time() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def _interaction(model: str) -> dict:
    created = _time()
    return {
        "id": f"interaction_{uuid4().hex}",
        "object": "interaction",
        "model": model,
        "created": created,
        "updated": created,
        "status": "in_progress",
    }


def _candidate(payload: dict) -> dict:
    candidates = payload.get("candidates", [])
    return candidates[0] if candidates else {}


def _parts(candidate: dict, include_thoughts: bool) -> Iterator[tuple[str, dict]]:
    for part in candidate.get("content", {}).get("parts", []):
        if "functionCall" in part:
            call = part["functionCall"]
            yield (
                "function_call",
                {
                    "type": "function_call",
                    "id": call.get("id") or f"call_{uuid4().hex}",
                    "name": call["name"],
                    "arguments": call.get("args", {}),
                },
            )
        elif part.get("text"):
            text = {"type": "text", "text": part["text"]}
            if part.get("thought"):
                if include_thoughts:
                    yield "thought", text
            else:
                yield "model_output", text


def _usage(payload: dict) -> dict:
    metadata = payload.get("usageMetadata", {})
    usage = {
        target: metadata[key]
        for key, target in _USAGE_FIELDS.items()
        if key in metadata
    }
    for key, target in _USAGE_BREAKDOWNS.items():
        if key in metadata:
            usage[target] = [
                {"modality": item["modality"].lower(), "tokens": item["tokenCount"]}
                for item in metadata[key]
                if item["modality"].lower()
                in {"text", "image", "audio", "video", "document"}
            ]
    return usage


def _status(reason: str | None, has_calls: bool) -> str:
    if reason == "MAX_TOKENS":
        return "incomplete"
    if reason == "CANCELLED":
        return "cancelled"
    if reason not in (None, "STOP", "FINISH_REASON_UNSPECIFIED"):
        return "failed"
    return "requires_action" if has_calls else "completed"


def interaction_response(
    model: str, response: dict, *, include_thoughts: bool = True
) -> dict:
    """Serialize a native, single-candidate Gemini response as an interaction."""
    candidate = _candidate(response)
    steps: list[dict] = []
    has_calls = False
    for kind, part in _parts(candidate, include_thoughts):
        if kind == "function_call":
            steps.append(part)
            has_calls = True
        else:
            field = "summary" if kind == "thought" else "content"
            if steps and steps[-1]["type"] == kind:
                steps[-1][field].append(part)
            else:
                steps.append({"type": kind, field: [part]})
    reason = candidate.get("finishReason") or response.get("promptFeedback", {}).get(
        "blockReason"
    )
    interaction = _interaction(model)
    interaction.update(status=_status(reason, has_calls), steps=steps)
    usage = _usage(response)
    if usage:
        interaction["usage"] = usage
    return interaction


class InteractionStream:
    """Serialize incremental native Gemini chunks to interaction SSE payloads."""

    def __init__(self, model: str, *, include_thoughts: bool = True):
        self._interaction = _interaction(model)
        self._include_thoughts = include_thoughts
        self._index = -1
        self._step: str | None = None
        self._reason: str | None = None
        self._has_calls = False
        self._usage: dict = {}

    def start(self) -> dict:
        """Return the opening interaction.created event."""
        return {
            "event_type": "interaction.created",
            "interaction": self._interaction.copy(),
        }

    def _stop(self, events: list[dict]) -> None:
        if self._step is not None:
            events.append({"event_type": "step.stop", "index": self._index})
            self._step = None

    def push(self, chunk: dict) -> list[dict]:
        """Return events for a chunk without buffering text for later chunks."""
        self._usage.update(_usage(chunk))
        candidate = _candidate(chunk)
        self._reason = (
            candidate.get("finishReason")
            or chunk.get("promptFeedback", {}).get("blockReason")
            or self._reason
        )
        events: list[dict] = []
        for kind, part in _parts(candidate, self._include_thoughts):
            call = kind == "function_call"
            if kind != self._step:
                self._stop(events)
                self._index += 1
                self._step = kind
                step = {**part, "arguments": {}} if call else {"type": kind}
                events.append(
                    {"event_type": "step.start", "index": self._index, "step": step}
                )
            if call:
                self._has_calls = True
                delta = {
                    "type": "arguments_delta",
                    "arguments": json.dumps(part["arguments"]),
                }
            elif kind == "thought":
                delta = {"type": "thought_summary", "content": part}
            else:
                delta = part
            events.append(
                {"event_type": "step.delta", "index": self._index, "delta": delta}
            )
            if call:
                self._stop(events)
        return events

    def finish(self) -> list[dict]:
        """Close the last step and return the interaction.completed event."""
        events: list[dict] = []
        self._stop(events)
        interaction = {
            **self._interaction,
            "updated": _time(),
            "status": _status(self._reason, self._has_calls),
        }
        if self._usage:
            interaction["usage"] = self._usage.copy()
        events.append(
            {"event_type": "interaction.completed", "interaction": interaction}
        )
        return events
