# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from pydantic import ValidationError

from omlx.api.gemini_interactions import (
    InteractionRequest,
    InteractionStream,
    interaction_chat_request,
    interaction_response,
)


def test_stateless_history_with_parallel_function_calls():
    tool = {"type": "function", "name": "lookup", "parameters": {"type": "object"}}
    request = InteractionRequest.model_validate(
        {
            "model": "org/local",
            "input": [
                {
                    "type": "user_input",
                    "content": [{"type": "text", "text": "Compare them."}],
                },
                {
                    "type": "thought",
                    "summary": [{"type": "text", "text": "Need both values."}],
                },
                {
                    "type": "function_call",
                    "name": "lookup",
                    "id": "first",
                    "arguments": {"n": 1},
                },
                {
                    "type": "function_call",
                    "name": "lookup",
                    "id": "second",
                    "arguments": {"n": 2},
                },
                {
                    "type": "function_result",
                    "call_id": "first",
                    "result": {"value": 42},
                },
                {"type": "function_result", "call_id": "second", "result": "54"},
            ],
            "tools": [tool],
            "system_instruction": "Be concise.",
            "generation_config": {"max_output_tokens": 128, "stop_sequences": ["END"]},
        }
    )

    chat = interaction_chat_request(request)
    system, user, assistant, first, second = chat.messages
    assert request.store is False
    assert chat.model == "org/local"
    assert (system.role, system.content) == ("system", "Be concise.")
    assert user.content[0].text == "Compare them."
    assert assistant.reasoning_content == "Need both values."
    assert [
        (call["id"], json.loads(call["function"]["arguments"]))
        for call in assistant.tool_calls
    ] == [
        ("first", {"n": 1}),
        ("second", {"n": 2}),
    ]
    assert (first.role, first.name, first.tool_call_id, json.loads(first.content)) == (
        "tool",
        "lookup",
        "first",
        {"value": 42},
    )
    assert (second.tool_call_id, second.content) == ("second", "54")
    assert chat.tools[0].function == {
        "name": "lookup",
        "parameters": {"type": "object"},
    }
    assert (chat.max_tokens, chat.stop) == (128, ["END"])


def test_inline_media_and_text_response_format():
    schema = {"type": "object", "properties": {"color": {"type": "string"}}}
    request = InteractionRequest.model_validate(
        {
            "model": "local",
            "input": [
                {"type": "text", "text": "Describe this image."},
                {"type": "image", "mime_type": "image/png", "data": "iVBORw0KGgo="},
            ],
            "response_format": [
                {"type": "text", "mime_type": "application/json", "schema": schema}
            ],
        }
    )
    chat = interaction_chat_request(request)
    assert (
        chat.messages[0].content[1].image_url.url
        == "data:image/png;base64,iVBORw0KGgo="
    )
    assert chat.structured_outputs.json_schema == schema


@pytest.mark.parametrize(
    "unsupported",
    [
        {"store": True},
        {"background": True},
        {"agent": "any"},
        {"previous_interaction_id": "earlier"},
        {"continuation_token": "resume"},
        {"environment": "remote"},
        {"cache_control": "off"},
        {"tools": [{"type": "google_search"}]},
        {"generation_config": {"tool_choice": "any"}},
        {
            "input": {
                "type": "image",
                "mime_type": "image/png",
                "uri": "https://example.test/a",
            }
        },
    ],
)
def test_interaction_rejects_unsupported_options(unsupported):
    with pytest.raises(ValidationError):
        InteractionRequest.model_validate(
            {"model": "local", "input": "Hello", **unsupported}
        )


def test_function_results_require_call_history():
    request = InteractionRequest(
        model="local",
        input=[
            {"type": "function_result", "call_id": "missing", "result": "response"},
        ],
    )
    with pytest.raises(
        ValueError, match="function_result must match a pending function_call"
    ):
        interaction_chat_request(request)


def _chunk(*parts, finish=None, usage=None):
    candidate = {"content": {"parts": list(parts)}}
    if finish:
        candidate["finishReason"] = finish
    chunk = {"candidates": [candidate]}
    if usage:
        chunk["usageMetadata"] = usage
    return chunk


def test_sync_response_steps_and_usage():
    response = interaction_response(
        "local",
        _chunk(
            {"text": "Think", "thought": True},
            {"text": "Let me check."},
            {"functionCall": {"id": "original", "name": "lookup", "args": {"n": 1}}},
            finish="STOP",
            usage={
                "promptTokenCount": 17,
                "candidatesTokenCount": 6,
                "totalTokenCount": 26,
                "thoughtsTokenCount": 3,
                "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 17}],
            },
        ),
    )
    assert (response["object"], response["model"], response["status"]) == (
        "interaction",
        "local",
        "requires_action",
    )
    assert response["steps"] == [
        {"type": "thought", "summary": [{"type": "text", "text": "Think"}]},
        {
            "type": "model_output",
            "content": [{"type": "text", "text": "Let me check."}],
        },
        {
            "type": "function_call",
            "id": "original",
            "name": "lookup",
            "arguments": {"n": 1},
        },
    ]
    assert response["usage"] == {
        "total_input_tokens": 17,
        "total_output_tokens": 6,
        "total_thought_tokens": 3,
        "total_tokens": 26,
        "input_tokens_by_modality": [{"modality": "text", "tokens": 17}],
    }


def test_stream_delivers_partial_text_and_closes_each_step():
    stream = InteractionStream("local")
    opened = stream.start()
    assert opened["event_type"] == "interaction.created"
    assert opened["interaction"]["status"] == "in_progress"
    assert stream.push(_chunk({"text": "Think", "thought": True})) == [
        {"event_type": "step.start", "index": 0, "step": {"type": "thought"}},
        {
            "event_type": "step.delta",
            "index": 0,
            "delta": {
                "type": "thought_summary",
                "content": {"type": "text", "text": "Think"},
            },
        },
    ]
    assert stream.push(_chunk({"text": "Hel"})) == [
        {"event_type": "step.stop", "index": 0},
        {"event_type": "step.start", "index": 1, "step": {"type": "model_output"}},
        {
            "event_type": "step.delta",
            "index": 1,
            "delta": {"type": "text", "text": "Hel"},
        },
    ]
    assert stream.push(_chunk({"text": "lo"}, finish="MAX_TOKENS")) == [
        {
            "event_type": "step.delta",
            "index": 1,
            "delta": {"type": "text", "text": "lo"},
        },
    ]
    assert stream.push({"usageMetadata": {"totalTokenCount": 45}}) == []
    stop, end = stream.finish()
    assert stop == {"event_type": "step.stop", "index": 1}
    assert end["event_type"] == "interaction.completed"
    assert end["interaction"] == {
        **opened["interaction"],
        "updated": end["interaction"]["updated"],
        "status": "incomplete",
        "usage": {"total_tokens": 45},
    }


def test_stream_has_distinct_function_call_steps():
    stream = InteractionStream("local", include_thoughts=False)
    events = stream.push(
        _chunk(
            {"text": "Think", "thought": True},
            {"functionCall": {"id": "one", "name": "lookup", "args": {"n": 1}}},
            {"functionCall": {"id": "two", "name": "lookup", "args": {"n": 1}}},
            finish="STOP",
        )
    )
    assert events == [
        {
            "event_type": "step.start",
            "index": 0,
            "step": {
                "type": "function_call",
                "id": "one",
                "name": "lookup",
                "arguments": {},
            },
        },
        {
            "event_type": "step.delta",
            "index": 0,
            "delta": {"type": "arguments_delta", "arguments": '{"n": 1}'},
        },
        {"event_type": "step.stop", "index": 0},
        {
            "event_type": "step.start",
            "index": 1,
            "step": {
                "type": "function_call",
                "id": "two",
                "name": "lookup",
                "arguments": {},
            },
        },
        {
            "event_type": "step.delta",
            "index": 1,
            "delta": {"type": "arguments_delta", "arguments": '{"n": 1}'},
        },
        {"event_type": "step.stop", "index": 1},
    ]
    assert stream.finish()[0]["interaction"]["status"] == "requires_action"
