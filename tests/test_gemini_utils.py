# SPDX-License-Identifier: Apache-2.0

import base64
import io
import json
import wave

import pytest
from PIL import Image
from pydantic import ValidationError

from omlx.api.embedding_models import EmbeddingInputItem
from omlx.api.gemini_models import (
    BatchEmbedContentsRequest,
    Content,
    CountTokensRequest,
    EmbedContentRequest,
    GenerateContentRequest,
    Part,
)
from omlx.api.gemini_utils import (
    embed_item,
    generate_chunk,
    generate_response,
    to_chat_request,
)
from omlx.api.openai_models import ChatCompletionChunk, ChatCompletionResponse

_TEXT = {"parts": [{"text": "Hello"}]}


def _generation(**options):
    return GenerateContentRequest.model_validate({"contents": [_TEXT], **options})


def _media(mime_type, data):
    return {
        "inlineData": {"mimeType": mime_type, "data": base64.b64encode(data).decode()}
    }


def _png():
    with io.BytesIO() as buf:
        Image.new("RGB", (1, 1)).save(buf, format="PNG")
        return _media("image/png", buf.getvalue())


@pytest.mark.parametrize(
    "options",
    [
        {"generation_config": {"temperature": 0.2}},
        {"generationConfig": {"candidateCount": 2}},
        {"generationConfig": {"candidateCount": True}},
        {"generationConfig": {"topK": 2.5}},
        {"generationConfig": {"responseModalities": ["AUDIO"]}},
        {"generationConfig": {"responseLogprobs": True}},
        {"generationConfig": {"responseSchema": {"type": "STRING"}}},
        {"cachedContent": "cachedContents/test"},
        {"tools": [{"googleSearch": {}}]},
        {"toolConfig": {"functionCallingConfig": {"mode": "ANY"}}},
        {
            "safetySettings": [
                {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"}
            ]
        },
        {"store": 0},
    ],
)
def test_wire_validation_rejects_unmapped_options(options):
    with pytest.raises(ValidationError):
        _generation(**options)


def test_count_tokens_accepts_exactly_one_input():
    bare = CountTokensRequest.model_validate({"contents": [_TEXT]})
    detailed = CountTokensRequest.model_validate(
        {"generateContentRequest": {"model": "models/local", "contents": [_TEXT]}}
    )
    assert bare.contents[0].parts[0].text == "Hello"
    assert detailed.generate_content_request.model == "models/local"
    with pytest.raises(
        ValidationError, match="either contents or generateContentRequest"
    ):
        CountTokensRequest.model_validate(
            {"contents": [_TEXT], "generateContentRequest": {"contents": [_TEXT]}}
        )


def test_generation_maps_system_sampling_and_legacy_schema():
    request = _generation(
        systemInstruction={"parts": [{"text": "System one"}, {"text": "System two"}]},
        generationConfig={
            "candidateCount": 1,
            "responseModalities": ["TEXT"],
            "temperature": 0,
            "topP": 0.8,
            "topK": 5.0,
            "seed": -1,
            "stopSequences": ["end"],
            "maxOutputTokens": 16,
            "thinkingConfig": {"includeThoughts": False, "thinkingBudget": 0},
            "responseMimeType": "application/json",
            "responseSchema": {
                "type": "OBJECT",
                "properties": {
                    "second": {"type": "STRING", "minLength": "1"},
                    "first": {"type": "INTEGER", "nullable": True},
                },
                "propertyOrdering": ["first", "second"],
                "required": ["first", "second"],
            },
        },
        safetySettings=[],
        store=False,
    )
    chat = to_chat_request("local", request)
    assert [(msg.role, msg.content) for msg in chat.messages] == [
        ("system", "System one\nSystem two"),
        ("user", "Hello"),
    ]
    assert (
        chat.temperature,
        chat.top_p,
        chat.top_k,
        chat.seed,
        chat.stop,
        chat.max_tokens,
    ) == (
        0.0,
        0.8,
        5,
        4294967295,
        ["end"],
        16,
    )
    assert (
        chat.enable_thinking,
        chat.thinking_budget,
        chat.stream_options.include_usage,
    ) == (False, 0, True)
    assert chat.response_format is None
    schema = chat.structured_outputs.json_schema
    assert list(schema["properties"]) == ["first", "second"]
    assert schema == {
        "type": "object",
        "properties": {
            "first": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
            "second": {"type": "string", "minLength": 1},
        },
        "required": ["first", "second"],
    }


@pytest.mark.parametrize("key", ["responseJsonSchema", "_responseJsonSchema"])
def test_accepts_rest_and_sdk_json_schema_spelling(key):
    request = _generation(
        generationConfig={
            "responseMimeType": "application/json",
            key: {"type": "string", "enum": ["x", "y"]},
        }
    )
    assert to_chat_request("local", request).structured_outputs.json_schema == {
        "type": "string",
        "enum": ["x", "y"],
    }


def test_generation_rejects_schema_keywords_the_backend_does_not_enforce():
    request = _generation(
        generationConfig={
            "responseFormat": {
                "text": {
                    "mimeType": "APPLICATION_JSON",
                    "schema": {"type": "array", "uniqueItems": True},
                }
            }
        }
    )
    with pytest.raises(
        ValueError, match="Unsupported response schema keyword: uniqueItems"
    ):
        to_chat_request("local", request)


def test_function_history_preserves_calls_and_matches_repeated_names():
    request = GenerateContentRequest.model_validate(
        {
            "contents": [
                _TEXT,
                {
                    "role": "model",
                    "parts": [
                        {"thought": True, "text": "thought"},
                        {
                            "functionCall": {
                                "name": "look_up",
                                "id": "call_gemini_0",
                                "args": {"id": 4},
                            }
                        },
                        {"functionCall": {"name": "look_up", "args": {"id": 4}}},
                    ],
                },
                {
                    "parts": [
                        {
                            "functionResponse": {
                                "name": "look_up",
                                "response": {"answer": "one"},
                            }
                        },
                        {
                            "functionResponse": {
                                "name": "look_up",
                                "response": {"answer": "two"},
                            }
                        },
                        {"text": "Compare both."},
                    ]
                },
            ],
            "tools": [
                {
                    "functionDeclarations": [
                        {
                            "name": "look_up",
                            "description": "Look up an ID.",
                            "parameters": {
                                "type": "OBJECT",
                                "properties": {"id": {"type": "INTEGER"}},
                            },
                        }
                    ]
                }
            ],
            "toolConfig": {"functionCallingConfig": {"mode": "AUTO"}},
        }
    )
    chat = to_chat_request("local", request)
    assert [msg.role for msg in chat.messages] == [
        "user",
        "assistant",
        "tool",
        "tool",
        "user",
    ]
    calls = chat.messages[1].tool_calls
    assert chat.messages[1].reasoning_content == "thought"
    assert [call["id"] for call in calls] == ["call_gemini_0", "call_gemini_1"]
    assert [json.loads(call["function"]["arguments"]) for call in calls] == [
        {"id": 4},
        {"id": 4},
    ]
    assert [
        (msg.tool_call_id, json.loads(msg.content)) for msg in chat.messages[2:4]
    ] == [("call_gemini_0", {"answer": "one"}), ("call_gemini_1", {"answer": "two"})]
    assert chat.messages[-1].content == "Compare both."
    assert [tool.function for tool in chat.tools] == [
        {
            "name": "look_up",
            "description": "Look up an ID.",
            "parameters": {"type": "object", "properties": {"id": {"type": "integer"}}},
        }
    ]


def test_sdk_nested_config_and_tool_schema_spellings():
    schema = {"type": "object", "properties": {"name": {"type": "string"}}}
    body = GenerateContentRequest.model_validate(
        {
            "contents": [{"parts": [{"text": "Look up a name."}]}],
            "generationConfig": {"thinkingConfig": {"thinking_budget": 0}},
            "tools": [
                {
                    "functionDeclarations": [
                        {"name": "lookup", "parameters_json_schema": schema}
                    ]
                }
            ],
        }
    )
    chat = to_chat_request("local", body)
    assert chat.thinking_budget == 0
    assert chat.enable_thinking is False
    assert chat.tools[0].function["parameters"] == schema


def test_rejects_unmatched_function_response():
    request = GenerateContentRequest.model_validate(
        {
            "contents": [
                {
                    "parts": [
                        {
                            "functionResponse": {
                                "name": "look_up",
                                "id": "absent",
                                "response": {},
                            }
                        },
                    ]
                }
            ]
        }
    )
    with pytest.raises(ValueError, match="No pending function call"):
        to_chat_request("local", request)


def test_inline_image_and_audio_reuse_shared_input_shapes():
    image = _png()
    with io.BytesIO() as buf:
        with wave.open(buf, "wb") as wav:
            wav.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
            wav.writeframes(b"\0\0")
        audio = _media("audio/wav", buf.getvalue())
    turn = {"parts": [{"text": "first"}, image, {"text": "second"}, audio]}
    request = GenerateContentRequest.model_validate({"contents": [turn]})
    chat = to_chat_request("local", request)
    image_uri = f"data:image/png;base64,{image['inlineData']['data']}"
    audio_uri = f"data:audio/wav;base64,{audio['inlineData']['data']}"
    assert [
        part.model_dump(exclude_none=True, exclude_unset=True)
        for part in chat.messages[0].content
    ] == [
        {"type": "text", "text": "first"},
        {"type": "image_url", "image_url": {"url": image_uri}},
        {"type": "text", "text": "second"},
        {"type": "input_audio", "input_audio": {"data": audio_uri, "format": "wav"}},
    ]
    assert embed_item(request.contents[0]) == EmbeddingInputItem(
        text="first\nsecond",
        image=image_uri,
        audio=audio_uri,
    )


@pytest.mark.parametrize(
    "data",
    [
        {"fileData": {"fileUri": "gs://example/object"}},
        {"text": "x", "inlineData": {"mimeType": "image/png", "data": "AA=="}},
        {"inlineData": {"mimeType": "image/png", "data": "not base64"}},
        _media("image/png", b"not an image"),
        _media("video/mp4", b"\0\0\0\x10ftypisom"),
    ],
)
def test_rejects_malformed_or_unsupported_parts(data):
    with pytest.raises(ValidationError):
        Part.model_validate(data)


def test_embedding_config_accepts_sdk_and_rest_shapes():
    batch = BatchEmbedContentsRequest.model_validate(
        {
            "requests": [
                {"model": "models/local", "content": _TEXT, "outputDimensionality": 5},
                {
                    "content": {"parts": [{"text": "second"}, {"text": "third"}]},
                    "embedContentConfig": {
                        "outputDimensionality": 4,
                        "autoTruncate": False,
                    },
                },
            ]
        }
    )
    assert [
        (r.model, r.output_dimensionality, r.auto_truncate, embed_item(r.content))
        for r in batch.requests
    ] == [
        ("models/local", 5, True, "Hello"),
        (None, 4, False, "second\nthird"),
    ]
    with pytest.raises(ValidationError, match="Conflicting outputDimensionality"):
        EmbedContentRequest.model_validate(
            {
                "content": _TEXT,
                "embedContentConfig": {"outputDimensionality": 5},
                "outputDimensionality": 4,
            }
        )
    with pytest.raises(ValueError, match="at most one image"):
        embed_item(Content.model_validate({"parts": [_png(), _png()]}))


_USAGE = {
    "prompt_tokens": 6,
    "completion_tokens": 8,
    "completion_tokens_details": {"reasoning_tokens": 3},
}
_NATIVE_USAGE = {
    "promptTokenCount": 6,
    "candidatesTokenCount": 5,
    "totalTokenCount": 14,
    "thoughtsTokenCount": 3,
}
_CALL = {"id": "call_1", "function": {"name": "look_up", "arguments": '{"id":4}'}}
_NATIVE_CALL = {"functionCall": {"id": "call_1", "name": "look_up", "args": {"id": 4}}}


def test_response_formats_thoughts_calls_finish_and_usage():
    response = ChatCompletionResponse.model_validate(
        {
            "id": "request-id",
            "model": "local",
            "usage": _USAGE,
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": "text",
                        "reasoning_content": "thought",
                        "tool_calls": [_CALL],
                    },
                }
            ],
        }
    )
    assert generate_response("local", response) == {
        "modelVersion": "local",
        "responseId": "request-id",
        "usageMetadata": _NATIVE_USAGE,
        "candidates": [
            {
                "index": 0,
                "finishReason": "STOP",
                "content": {
                    "role": "model",
                    "parts": [{"text": "text"}, _NATIVE_CALL],
                },
            }
        ],
    }
    with_thoughts = generate_response("local", response, include_thoughts=True)
    assert with_thoughts["candidates"][0]["content"]["parts"][0] == {
        "text": "thought",
        "thought": True,
    }


def test_stream_emits_native_parts_and_omits_nonvisible_deltas():
    def chunk(**payload):
        return ChatCompletionChunk.model_validate(
            {"id": "request-id", "model": "local", **payload}
        )

    thought = chunk(
        choices=[{"delta": {"role": "assistant", "reasoning_content": "thought"}}]
    )
    assert generate_chunk("local", thought) is None
    visible = generate_chunk("local", thought, include_thoughts=True)
    assert visible["candidates"][0]["content"]["parts"] == [
        {"text": "thought", "thought": True}
    ]
    calls = chunk(
        choices=[{"delta": {"tool_calls": [_CALL, {**_CALL, "id": "call_2"}]}}]
    )
    parts = generate_chunk("local", calls)["candidates"][0]["content"]["parts"]
    assert parts == [
        _NATIVE_CALL,
        {"functionCall": {"id": "call_2", "name": "look_up", "args": {"id": 4}}},
    ]
    finish = chunk(choices=[{"delta": {}, "finish_reason": "length"}])
    assert generate_chunk("local", finish)["candidates"] == [
        {"index": 0, "finishReason": "MAX_TOKENS"}
    ]
    assert generate_chunk("local", chunk(choices=[], usage=_USAGE)) == {
        "modelVersion": "local",
        "responseId": "request-id",
        "usageMetadata": _NATIVE_USAGE,
    }
