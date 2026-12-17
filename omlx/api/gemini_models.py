# SPDX-License-Identifier: Apache-2.0
"""Request models for the stateless Gemini Developer API."""

from base64 import b64decode
from binascii import Error as Base64Error
from typing import Annotated, Literal, Self

from pydantic import (
    AfterValidator,
    AliasChoices,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    JsonValue,
    field_validator,
    model_validator,
)
from pydantic.alias_generators import to_camel

_NonEmpty = Annotated[str, Field(min_length=1)]
_FunctionName = Annotated[str, Field(pattern=r"^[a-zA-Z_][a-zA-Z0-9_.:\-]{0,127}$")]
_JsonObject = dict[str, JsonValue]


def _require_false(value: bool) -> bool:
    if value:
        raise ValueError("This option is not supported")
    return value


def _integral_top_k(value: object) -> object:
    # The Google Python SDK serializes topK as a float.
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


_Disabled = Annotated[bool, AfterValidator(_require_false)]


class _WireModel(BaseModel):
    model_config = ConfigDict(
        alias_generator=to_camel, extra="forbid", strict=True, allow_inf_nan=False
    )


_MEDIA_SIGNATURES = {
    "image/png": (b"\x89PNG\r\n\x1a\n",),
    "image/jpeg": (b"\xff\xd8\xff",),
    "image/jpg": (b"\xff\xd8\xff",),
    "image/gif": (b"GIF87a", b"GIF89a"),
    "image/bmp": (b"BM",),
    "image/tiff": (b"II*\x00", b"MM\x00*"),
    "image/webp": (b"RIFF",),
    "audio/wav": (b"RIFF",),
    "audio/x-wav": (b"RIFF",),
    "audio/flac": (b"fLaC",),
    "audio/x-flac": (b"fLaC",),
}


class InlineData(_WireModel):
    """Base64 bytes of a supported local image or audio format."""

    model_config = ConfigDict(populate_by_name=True)

    mime_type: str
    data: _NonEmpty

    @model_validator(mode="after")
    def _check_media(self) -> Self:
        if self.mime_type not in _MEDIA_SIGNATURES:
            raise ValueError(f"Unsupported inline media MIME type: {self.mime_type}")
        try:
            data = b64decode(self.data, validate=True)
        except (Base64Error, ValueError) as exc:
            raise ValueError("inlineData.data must be valid base64") from exc
        # The shared loaders sniff bytes rather than trusting the MIME type.
        if not data.startswith(_MEDIA_SIGNATURES[self.mime_type]) or (
            data.startswith(b"RIFF")
            and data[8:12] != (b"WEBP" if self.mime_type == "image/webp" else b"WAVE")
        ):
            raise ValueError("inlineData.data does not match its mimeType")
        return self


class _FunctionCall(_WireModel):
    name: _FunctionName
    id: _NonEmpty | None = None
    args: _JsonObject = Field(default_factory=dict)


class _FunctionResponse(_WireModel):
    name: _FunctionName
    id: _NonEmpty | None = None
    response: _JsonObject
    parts: list[JsonValue] = Field(default_factory=list, max_length=0)
    will_continue: _Disabled = False
    scheduling: Literal["SCHEDULING_UNSPECIFIED"] | None = None


class Part(_WireModel):
    """One text, inline media, function call, or function response part."""

    text: str | None = None
    inline_data: InlineData | None = None
    function_call: _FunctionCall | None = None
    function_response: _FunctionResponse | None = None
    thought: bool = False

    @model_validator(mode="after")
    def _check_payload(self) -> Self:
        payloads = (
            self.text,
            self.inline_data,
            self.function_call,
            self.function_response,
        )
        if sum(payload is not None for payload in payloads) != 1:
            raise ValueError("Part must contain exactly one supported payload")
        if self.thought and self.text is None:
            raise ValueError("Only text parts can carry a thought")
        return self


class Content(_WireModel):
    """One turn of a Gemini conversation, or one embedding input."""

    role: Literal["user", "model", "function"] | None = None
    parts: list[Part] = Field(min_length=1)


class _FunctionDeclaration(_WireModel):
    model_config = ConfigDict(populate_by_name=True)

    name: _FunctionName
    description: str | None = None
    parameters: _JsonObject | None = None
    parameters_json_schema: _JsonObject | None = None
    behavior: Literal["UNSPECIFIED"] | None = None

    @model_validator(mode="after")
    def _check_parameters(self) -> Self:
        if self.parameters is not None and self.parameters_json_schema is not None:
            raise ValueError("Use either parameters or parametersJsonSchema, not both")
        return self


class _Tool(_WireModel):
    function_declarations: list[_FunctionDeclaration] = Field(min_length=1)


class _FunctionCallingConfig(_WireModel):
    mode: Literal["AUTO", "NONE", "MODE_UNSPECIFIED"] = "AUTO"
    allowed_function_names: list[str] = Field(default_factory=list, max_length=0)
    stream_function_call_arguments: _Disabled = False


class _ToolConfig(_WireModel):
    function_calling_config: _FunctionCallingConfig = Field(
        default_factory=_FunctionCallingConfig
    )
    include_server_side_tool_invocations: _Disabled = False


class _ThinkingConfig(_WireModel):
    model_config = ConfigDict(populate_by_name=True)

    include_thoughts: bool = False
    thinking_budget: int | None = Field(default=None, ge=0)
    thinking_level: (
        Literal[
            "THINKING_LEVEL_UNSPECIFIED", "MINIMAL", "LOW", "MEDIUM", "HIGH", "XHIGH"
        ]
        | None
    ) = None

    @field_validator("thinking_level", mode="before")
    @classmethod
    def _normalize_level(cls, value: object) -> object:
        return value.upper() if isinstance(value, str) else value


class _TextResponseFormat(_WireModel):
    mime_type: Literal["APPLICATION_JSON", "TEXT_PLAIN", "MIME_TYPE_UNSPECIFIED"] = (
        "TEXT_PLAIN"
    )
    json_schema: _JsonObject | None = Field(default=None, alias="schema")


class _ResponseFormat(_WireModel):
    text: _TextResponseFormat = Field(default_factory=_TextResponseFormat)


class _GenerationConfig(_WireModel):
    candidate_count: int = Field(default=1, ge=1, le=1)
    response_modalities: list[Literal["TEXT"]] = Field(
        default_factory=list, max_length=1
    )
    max_output_tokens: int | None = Field(default=None, gt=0)
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, ge=0, le=1)
    top_k: Annotated[int, Field(gt=0), BeforeValidator(_integral_top_k)] | None = None
    presence_penalty: float | None = Field(default=None, ge=-2, le=2)
    frequency_penalty: float | None = Field(default=None, ge=-2, le=2)
    seed: int | None = Field(default=None, ge=-(2**31), lt=2**31)
    stop_sequences: list[_NonEmpty] | None = Field(default=None, max_length=5)
    response_mime_type: Literal["text/plain", "application/json"] | None = None
    response_schema: _JsonObject | None = None
    response_json_schema: _JsonObject | None = Field(
        default=None,
        validation_alias=AliasChoices("responseJsonSchema", "_responseJsonSchema"),
    )
    response_format: _ResponseFormat | None = None
    thinking_config: _ThinkingConfig = Field(default_factory=_ThinkingConfig)
    response_logprobs: _Disabled = False
    enable_enhanced_civic_answers: _Disabled = False
    enable_affective_dialog: _Disabled = False
    media_resolution: Literal["MEDIA_RESOLUTION_UNSPECIFIED"] | None = None

    @model_validator(mode="after")
    def _check_response_schema(self) -> Self:
        if self.response_format is not None:
            if any(
                value is not None
                for value in (
                    self.response_mime_type,
                    self.response_schema,
                    self.response_json_schema,
                )
            ):
                raise ValueError(
                    "responseFormat cannot be combined with legacy response format fields"
                )
            text = self.response_format.text
            if text.json_schema is not None and text.mime_type != "APPLICATION_JSON":
                raise ValueError(
                    "responseFormat.text.schema requires mimeType APPLICATION_JSON"
                )
        if self.response_schema is not None and self.response_json_schema is not None:
            raise ValueError(
                "Use either responseSchema or responseJsonSchema, not both"
            )
        if (
            self.response_schema is not None or self.response_json_schema is not None
        ) and (self.response_mime_type != "application/json"):
            raise ValueError(
                "A response schema requires responseMimeType application/json"
            )
        return self


class GenerateContentRequest(_WireModel):
    """Supported request fields for generateContent and streamGenerateContent."""

    contents: list[Content] = Field(min_length=1)
    model: _NonEmpty | None = None
    system_instruction: Content | None = None
    generation_config: _GenerationConfig = Field(default_factory=_GenerationConfig)
    tools: list[_Tool] = Field(default_factory=list)
    tool_config: _ToolConfig = Field(default_factory=_ToolConfig)
    safety_settings: list[JsonValue] = Field(default_factory=list, max_length=0)
    store: _Disabled = False
    service_tier: Literal["unspecified", "standard"] | None = None


class CountTokensRequest(_WireModel):
    """A bare turn list or a full generation request to count."""

    contents: list[Content] | None = Field(default=None, min_length=1)
    generate_content_request: GenerateContentRequest | None = None

    @model_validator(mode="after")
    def _check_input(self) -> Self:
        if (self.contents is None) == (self.generate_content_request is None):
            raise ValueError("Use either contents or generateContentRequest, not both")
        return self


class _EmbedContentConfig(_WireModel):
    output_dimensionality: int | None = Field(default=None, gt=0)
    task_type: Literal["TASK_TYPE_UNSPECIFIED"] | None = None
    title: Literal[""] | None = None
    auto_truncate: bool | None = None
    document_ocr: _Disabled = False
    audio_track_extraction: _Disabled = False


class EmbedContentRequest(_WireModel):
    """One Content to embed, with optional output truncation."""

    model: _NonEmpty | None = None
    content: Content
    embed_content_config: _EmbedContentConfig | None = None
    output_dimensionality: int | None = Field(default=None, gt=0)
    auto_truncate: bool | None = None
    task_type: Literal["TASK_TYPE_UNSPECIFIED"] | None = None
    title: Literal[""] | None = None

    @model_validator(mode="after")
    def _merge_config(self) -> Self:
        if self.embed_content_config is not None:
            dimensions = self.embed_content_config.output_dimensionality
            if dimensions is not None:
                if self.output_dimensionality not in (None, dimensions):
                    raise ValueError("Conflicting outputDimensionality values")
                self.output_dimensionality = dimensions
            truncate = self.embed_content_config.auto_truncate
            if truncate is not None:
                if self.auto_truncate not in (None, truncate):
                    raise ValueError("Conflicting autoTruncate values")
                self.auto_truncate = truncate
        if self.auto_truncate is None:
            self.auto_truncate = True
        return self


class BatchEmbedContentsRequest(_WireModel):
    """A batch of independent embedding requests, in wire order."""

    requests: list[EmbedContentRequest] = Field(min_length=1)
