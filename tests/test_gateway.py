# SPDX-License-Identifier: Apache-2.0
"""Tests for gateway providers, models, converters and forwarding."""

import json
import stat

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from starlette.requests import Request

from omlx import server
from omlx.admin import gateway_routes
from omlx.engine_pool import EnginePool
from omlx.exceptions import GatewayModelError
from omlx.gateway.config import (
    GatewayModelConfig,
    GatewayStore,
    ProviderConfig,
    validate_model_for_provider,
)
from omlx.gateway.formats import anthropic, gemini, openai_chat, responses
from omlx.gateway.hub import Finish, ReasoningDelta, TextDelta, ToolCall, Usage
from omlx.gateway.service import GatewayService
from omlx.gateway.sse import SSEParser
from omlx.model_settings import ModelSettings, ModelSettingsManager
from omlx.settings import GlobalSettings


def _provider(api_format="openai", **fields):
    base = {
        "openai": "https://api.example.com/v1",
        "anthropic": "https://api.anthropic.com",
        "gemini": "https://generativelanguage.googleapis.com",
        "omlx": "http://studio.local:8000",
    }[api_format]
    return ProviderConfig(
        id=api_format, name=api_format, api_format=api_format, base_url=base,
        api_key="sk-test-1234", **fields,
    )


def _model(provider_id="openai", **fields):
    return GatewayModelConfig(
        id=fields.pop("id", "remote"), provider_id=provider_id,
        upstream_model=fields.pop("upstream_model", "up-model"), **fields,
    )


class _Upstream:
    """Records requests and answers each with a queued httpx response."""

    def __init__(self, *responses: httpx.Response):
        self.responses = list(responses)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.responses.pop(0)

    def body(self, index=0) -> dict:
        return json.loads(self.requests[index].content)


def _sse(*frames: tuple[str | None, dict | str]) -> bytes:
    out = []
    for event, data in frames:
        text = data if isinstance(data, str) else json.dumps(data)
        out.append((f"event: {event}\n" if event else "") + f"data: {text}\n\n")
    return "".join(out).encode()


@pytest.fixture
def gateway(tmp_path):
    def build(provider, model, upstream, settings: ModelSettings | None = None):
        store = GatewayStore(tmp_path)
        store.providers[provider.id] = provider
        store.models[model.id] = model
        pool = EnginePool()
        manager = ModelSettingsManager(tmp_path)
        if settings is not None:
            manager.set_settings(model.id, settings)
        service = GatewayService(
            store,
            pool,
            manager,
            resolve_model_id=lambda m: pool.resolve_model_id(m, manager),
            check_model_access=lambda m: None,
            fallback_model=lambda: None,
            default_max_tokens=lambda: 4096,
            transport=httpx.MockTransport(upstream),
        )
        service.register_all()
        return service

    return build


def _http_request(path="/v1/chat/completions", headers=None, query=b""):
    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": path,
            "query_string": query,
            "headers": [(k.encode(), v.encode()) for k, v in (headers or {}).items()],
        }
    )


async def _body(response) -> bytes:
    if hasattr(response, "body_iterator"):
        chunks = [c if isinstance(c, bytes) else c.encode() async for c in response.body_iterator]
        return b"".join(chunks)
    return response.body


# ---------------------------------------------------------------------------
# Config and store
# ---------------------------------------------------------------------------


def test_store_round_trip_is_owner_only(tmp_path):
    store = GatewayStore(tmp_path)
    store.providers["openai"] = _provider()
    store.models["remote"] = _model(max_output_tokens=512, forced_params={"seed": 1})
    store.save()

    assert stat.S_IMODE(store.path.stat().st_mode) == 0o600
    loaded = GatewayStore(tmp_path)
    assert loaded.providers == store.providers
    assert loaded.models == store.models


def test_store_skips_model_whose_provider_cannot_serve_it(tmp_path):
    (tmp_path / "gateway.json").write_text(
        json.dumps(
            {
                "providers": [_provider("anthropic").model_dump()],
                "models": [
                    _model("anthropic", id="chat").model_dump(),
                    _model("anthropic", id="emb", model_type="embedding").model_dump(),
                ],
            }
        )
    )
    assert list(GatewayStore(tmp_path).models) == ["chat"]


def test_provider_base_url_drops_sdk_version_segment():
    provider = ProviderConfig(
        id="a", name="A", api_format="anthropic", base_url="https://api.anthropic.com/v1/"
    )
    assert provider.base_url == "https://api.anthropic.com"


def test_model_type_matrix():
    with pytest.raises(ValueError, match="cannot serve audio_music"):
        validate_model_for_provider(_model(model_type="audio_music"), _provider())
    validate_model_for_provider(_model("omlx", model_type="audio_music"), _provider("omlx"))


# ---------------------------------------------------------------------------
# Engine pool
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_gateway_entry_survives_rescan_and_never_loads(tmp_path):
    pool = EnginePool()
    pool.register_gateway_model("remote", "embedding")
    pool.discover_models([str(tmp_path)])

    entry = pool.get_entry("remote")
    assert (entry.source_type, entry.engine_type, entry.estimated_size) == (
        "gateway",
        "embedding",
        0,
    )
    with pytest.raises(GatewayModelError):
        await pool.get_engine("remote")


# ---------------------------------------------------------------------------
# Converters
# ---------------------------------------------------------------------------


def test_anthropic_request_to_hub():
    hub = anthropic.hub_request(
        {
            "model": "m",
            "max_tokens": 100,
            "system": [{"type": "text", "text": "Be brief."}],
            "stop_sequences": ["END"],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Look"},
                        {
                            "type": "image",
                            "source": {"type": "base64", "media_type": "image/png", "data": "AAA"},
                        },
                    ],
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "hmm", "signature": "s"},
                        {"type": "tool_use", "id": "t1", "name": "lookup", "input": {"q": 1}},
                    ],
                },
                {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "42"}],
                },
            ],
            "tools": [
                {"name": "lookup", "description": "d", "input_schema": {"type": "object"}},
                {"type": "web_search_20250305", "name": "web_search"},
            ],
            "tool_choice": {"type": "any"},
        }
    )
    assert hub == {
        "messages": [
            {"role": "system", "content": "Be brief."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Look"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
                ],
            },
            {
                "role": "assistant",
                "content": None,
                "reasoning_content": "hmm",
                "tool_calls": [
                    {
                        "id": "t1",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": '{"q": 1}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "t1", "content": "42"},
        ],
        "max_tokens": 100,
        "stop": ["END"],
        "tools": [
            {
                "type": "function",
                "function": {"name": "lookup", "description": "d", "parameters": {"type": "object"}},
            }
        ],
        "tool_choice": "required",
    }


def test_hub_to_anthropic_request_groups_tool_results():
    body = anthropic.upstream_request(
        {
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": "calling",
                    "tool_calls": [
                        {"id": "a", "function": {"name": "f", "arguments": '{"x": 1}'}},
                        {"id": "b", "function": {"name": "f", "arguments": ""}},
                    ],
                },
                {"role": "tool", "tool_call_id": "a", "content": "1"},
                {"role": "tool", "tool_call_id": "b", "content": "2"},
            ],
            "tool_choice": "required",
            "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}],
            "reasoning_effort": "low",
        },
        "claude",
        stream=False,
        default_max_tokens=8192,
    )
    assert body == {
        "model": "claude",
        "max_tokens": 8192,
        "stream": False,
        "system": "sys",
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "hi"}]},
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "calling"},
                    {"type": "tool_use", "id": "a", "name": "f", "input": {"x": 1}},
                    {"type": "tool_use", "id": "b", "name": "f", "input": {}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "a", "content": "1"},
                    {"type": "tool_result", "tool_use_id": "b", "content": "2"},
                ],
            },
        ],
        "tools": [{"name": "f", "description": "", "input_schema": {"type": "object"}}],
        "tool_choice": {"type": "any"},
        "thinking": {"type": "enabled", "budget_tokens": 2048},
    }


def test_responses_round_trip_through_hub():
    hub = responses.hub_request(
        {
            "model": "m",
            "instructions": "sys",
            "input": [
                {"role": "user", "content": [{"type": "input_text", "text": "hi"}]},
                {"type": "function_call", "call_id": "c1", "name": "f", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "c1", "output": "ok"},
            ],
            "max_output_tokens": 50,
            "text": {"format": {"type": "json_object"}},
            "reasoning": {"effort": "high"},
        }
    )
    body = responses.upstream_request(hub, "gpt", stream=True)
    assert body == {
        "model": "gpt",
        "stream": True,
        "store": False,
        "instructions": "sys",
        "input": [
            {"role": "user", "content": [{"type": "input_text", "text": "hi"}]},
            {"type": "function_call", "call_id": "c1", "name": "f", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c1", "output": "ok"},
        ],
        "max_output_tokens": 50,
        "text": {"format": {"type": "json_object"}},
        "reasoning": {"effort": "high"},
    }


def test_responses_previous_response_id_needs_responses_provider():
    with pytest.raises(ValueError, match="previous_response_id"):
        responses.hub_request({"input": "hi", "previous_response_id": "resp_1"})


def test_hub_to_gemini_request():
    body = gemini.upstream_request(
        {
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"id": "c", "function": {"name": "f", "arguments": '{"a": 1}'}}],
                },
                {"role": "tool", "tool_call_id": "c", "content": "done"},
            ],
            "max_tokens": 64,
            "top_k": 5,
            "tool_choice": "none",
        }
    )
    assert body == {
        "contents": [
            {"role": "user", "parts": [{"text": "hi"}]},
            {
                "role": "model",
                "parts": [
                    {
                        "functionCall": {"name": "f", "args": {"a": 1}},
                        "thoughtSignature": "skip_thought_signature_validator",
                    }
                ],
            },
            {
                "role": "user",
                "parts": [{"functionResponse": {"name": "f", "response": {"content": "done"}}}],
            },
        ],
        "systemInstruction": {"parts": [{"text": "sys"}]},
        "generationConfig": {"topK": 5, "maxOutputTokens": 64},
        "toolConfig": {"functionCallingConfig": {"mode": "NONE"}},
    }


def test_openai_stream_decoder_joins_tool_call_fragments():
    decoder = openai_chat.StreamDecoder()
    frames = [
        {"choices": [{"delta": {"reasoning": "think"}}]},
        {"choices": [{"delta": {"content": "Hi"}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c", "function": {"name": "f", "arguments": '{"a"'}}]}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": ": 1}"}}]}, "finish_reason": "tool_calls"}]},
        {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 4}},
    ]
    events = [e for f in frames for e in decoder.feed(None, json.dumps(f))]
    events += decoder.feed(None, "[DONE]") + decoder.close()
    assert events == [
        ReasoningDelta("think"),
        TextDelta("Hi"),
        Usage(prompt_tokens=3, completion_tokens=4),
        ToolCall("c", "f", '{"a": 1}'),
        Finish("tool_calls"),
    ]


def test_sse_parser_handles_split_frames():
    parser = SSEParser()
    first = parser.feed(b"event: a\ndata: {\"x\"")
    rest = parser.feed(b": 1}\n\ndata: tail")
    assert (first, rest, parser.close()) == ([], [("a", '{"x": 1}')], [(None, "tail")])


def test_anthropic_stream_to_responses_stream():
    decoder = anthropic.StreamDecoder()
    frames = [
        {"type": "message_start", "message": {"usage": {"input_tokens": 7, "output_tokens": 1}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hel"}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "lo"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "max_tokens"}, "usage": {"output_tokens": 2}},
        {"type": "message_stop"},
    ]
    events = [e for f in frames for e in decoder.feed(f["type"], json.dumps(f))]
    events += decoder.close()
    encoder = responses.StreamEncoder("local")
    text = encoder.start() + "".join(encoder.encode(e) for e in events) + encoder.close()
    parsed = SSEParser().feed(text.encode())
    kinds = [kind for kind, _ in parsed]
    assert kinds == [
        "response.created",
        "response.in_progress",
        "response.output_item.added",
        "response.content_part.added",
        "response.output_text.delta",
        "response.output_text.delta",
        "response.output_text.done",
        "response.content_part.done",
        "response.output_item.done",
        "response.incomplete",
    ]
    final = json.loads(parsed[-1][1])["response"]
    assert (final["status"], final["incomplete_details"], final["usage"]["input_tokens"],
            final["usage"]["output_tokens"], final["output"][0]["content"][0]["text"]) == (
        "incomplete", {"reason": "max_output_tokens"}, 7, 2, "Hello"
    )


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_same_format_is_forwarded_with_overrides(gateway):
    raw = b'{"id":"x","choices":[],"usage":{"prompt_tokens":1,"completion_tokens":2}}'
    upstream = _Upstream(httpx.Response(200, content=raw, headers={"content-type": "application/json"}))
    service = gateway(
        _provider(),
        _model(max_output_tokens=100, forced_params={"seed": 7, "user": None}),
        upstream,
        ModelSettings(temperature=0.3),
    )
    target = service.match("remote", "llm")
    response = await service.handle_llm(
        target,
        "openai_chat",
        {"model": "remote", "messages": [], "max_tokens": 500, "user": "u", "extra": {"k": 1}},
        _http_request(),
    )

    assert await _body(response) == raw
    request = upstream.requests[0]
    assert str(request.url) == "https://api.example.com/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer sk-test-1234"
    assert upstream.body() == {
        "model": "up-model",
        "messages": [],
        "max_tokens": 100,
        "extra": {"k": 1},
        "temperature": 0.3,
        "seed": 7,
    }


@pytest.mark.asyncio
async def test_anthropic_request_converted_for_openai_provider(gateway):
    upstream = _Upstream(
        httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": "Sunny",
                            "tool_calls": [
                                {"id": "c1", "function": {"name": "weather", "arguments": '{"city": "Oslo"}'}}
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5,
                          "prompt_tokens_details": {"cached_tokens": 4}},
            },
        )
    )
    service = gateway(_provider(), _model(), upstream)
    response = await service.handle_llm(
        service.match("remote", "llm"),
        "anthropic",
        {"model": "remote", "max_tokens": 64, "messages": [{"role": "user", "content": "Weather?"}]},
        _http_request("/v1/messages"),
    )

    assert upstream.body() == {
        "model": "up-model",
        "messages": [{"role": "user", "content": "Weather?"}],
        "stream": False,
        "max_tokens": 64,
    }
    data = json.loads(await _body(response))
    assert (data["content"], data["stop_reason"], data["usage"]) == (
        [
            {"type": "text", "text": "Sunny"},
            {"type": "tool_use", "id": "c1", "name": "weather", "input": {"city": "Oslo"}},
        ],
        "tool_use",
        {"input_tokens": 6, "output_tokens": 5, "cache_read_input_tokens": 4},
    )


@pytest.mark.asyncio
async def test_openai_stream_converted_from_anthropic_provider(gateway):
    stream = _sse(
        ("message_start", {"type": "message_start", "message": {"usage": {"input_tokens": 3}}}),
        ("content_block_start", {"type": "content_block_start", "index": 0,
                                 "content_block": {"type": "tool_use", "id": "t", "name": "f", "input": {}}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                 "delta": {"type": "input_json_delta", "partial_json": "{}"}}),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "tool_use"},
                           "usage": {"output_tokens": 9}}),
    )
    upstream = _Upstream(httpx.Response(200, content=stream, headers={"content-type": "text/event-stream"}))
    service = gateway(_provider("anthropic"), _model("anthropic", max_output_tokens=200), upstream)
    response = await service.handle_llm(
        service.match("remote", "llm"),
        "openai_chat",
        {"model": "remote", "stream": True, "stream_options": {"include_usage": True},
         "messages": [{"role": "user", "content": "go"}]},
        _http_request(),
    )

    assert str(upstream.requests[0].url) == "https://api.anthropic.com/v1/messages"
    assert upstream.requests[0].headers["x-api-key"] == "sk-test-1234"
    assert upstream.body()["max_tokens"] == 200
    frames = [data for _, data in SSEParser().feed(await _body(response))]
    chunks = [json.loads(f) for f in frames[:-1]]
    assert frames[-1] == "[DONE]"
    assert [c["choices"][0]["delta"] for c in chunks[:-1]] == [
        {"role": "assistant", "content": ""},
        {"tool_calls": [{"index": 0, "id": "t", "type": "function",
                         "function": {"name": "f", "arguments": "{}"}}]},
        {},
    ]
    assert chunks[-2]["choices"][0]["finish_reason"] == "tool_calls"
    assert chunks[-1]["usage"]["prompt_tokens"] == 3
    assert chunks[-1]["usage"]["completion_tokens"] == 9


@pytest.mark.asyncio
async def test_legacy_completions_forwarded_for_responses_model(gateway):
    upstream = _Upstream(httpx.Response(200, json={"choices": [{"text": "ok"}]}))
    service = gateway(_provider(), _model(llm_api="responses"), upstream)
    response = await service.handle_llm(
        service.match("remote", "llm"), "completions",
        {"model": "remote", "prompt": "Say ok"}, _http_request("/v1/completions"),
    )
    assert response.status_code == 200
    assert str(upstream.requests[0].url) == "https://api.example.com/v1/completions"
    assert upstream.body() == {"model": "up-model", "prompt": "Say ok"}


@pytest.mark.asyncio
async def test_upstream_error_is_relayed_unchanged(gateway):
    error = b'{"error":{"message":"slow down","type":"rate_limit"}}'
    upstream = _Upstream(httpx.Response(429, content=error, headers={"content-type": "application/json"}))
    service = gateway(_provider(), _model(), upstream)
    response = await service.handle_llm(
        service.match("remote", "llm"), "openai_chat",
        {"model": "remote", "messages": []}, _http_request(),
    )
    assert (response.status_code, await _body(response)) == (429, error)


@pytest.mark.asyncio
async def test_converted_upstream_error_keeps_status(gateway):
    upstream = _Upstream(httpx.Response(401, json={"error": {"message": "bad key"}}))
    service = gateway(_provider(), _model(), upstream)
    with pytest.raises(HTTPException) as exc_info:
        await service.handle_llm(
            service.match("remote", "llm"), "anthropic",
            {"model": "remote", "max_tokens": 5, "messages": []}, _http_request("/v1/messages"),
        )
    assert (exc_info.value.status_code, exc_info.value.detail) == (401, "bad key")


def test_match_rejects_wrong_endpoint_and_disabled_model(gateway):
    service = gateway(_provider(), _model(model_type="embedding"), _Upstream())
    with pytest.raises(HTTPException) as wrong:
        service.match("remote", "llm")
    service.store.models["remote"] = _model(model_type="embedding", enabled=False)
    with pytest.raises(HTTPException) as disabled:
        service.match("remote", "embedding")
    assert (wrong.value.status_code, disabled.value.status_code) == (400, 403)
    assert service.match("local-model", "llm") is None


@pytest.mark.asyncio
async def test_openai_embeddings_converted_for_gemini(gateway):
    upstream = _Upstream(
        httpx.Response(200, json={"embeddings": [{"values": [0.5, 1.0]}, {"values": [0.0, 2.0]}]})
    )
    service = gateway(_provider("gemini"), _model("gemini", model_type="embedding"), upstream)
    response = await service.handle_openai_embeddings(
        service.match("remote", "embedding"),
        {"model": "remote", "input": ["a", "b"], "dimensions": 2},
    )
    assert str(upstream.requests[0].url) == (
        "https://generativelanguage.googleapis.com/v1beta/models/up-model:batchEmbedContents"
    )
    assert upstream.body() == {
        "requests": [
            {"model": "models/up-model", "content": {"parts": [{"text": "a"}]}, "outputDimensionality": 2},
            {"model": "models/up-model", "content": {"parts": [{"text": "b"}]}, "outputDimensionality": 2},
        ]
    }
    data = json.loads(await _body(response))
    assert [d["embedding"] for d in data["data"]] == [[0.5, 1.0], [0.0, 2.0]]


# ---------------------------------------------------------------------------
# Server routes
# ---------------------------------------------------------------------------


@pytest.fixture
def routed_server(gateway, monkeypatch, tmp_path):
    upstream = _Upstream()
    service = gateway(_provider("omlx"), _model("omlx", id="org/remote"), upstream)
    settings = GlobalSettings(base_path=tmp_path)
    settings.server.host = "127.0.0.1"
    service._check_access = server.check_model_access
    for name, value in {
        "engine_pool": service._pool,
        "settings_manager": service._settings_manager,
        "gateway": service,
        "global_settings": settings,
        "api_key": None,
        "bind_host": "127.0.0.1",
    }.items():
        monkeypatch.setattr(server._server_state, name, value)
    return TestClient(server.app), upstream, service, settings


def test_routes_forward_gateway_models_and_list_them(routed_server):
    client, upstream, _, _ = routed_server
    upstream.responses.append(
        httpx.Response(200, content=b'{"ok":true}', headers={"content-type": "application/json"})
    )
    response = client.post("/v1/messages", json={"model": "org/remote", "max_tokens": 8, "messages": []})

    assert (response.status_code, response.json()) == (200, {"ok": True})
    assert str(upstream.requests[0].url) == "http://studio.local:8000/v1/messages"
    listed = {m["id"]: m for m in client.get("/v1/models").json()["data"]}
    assert listed["org/remote"]["max_model_len"] is None


def test_hidden_gateway_model_needs_admin_key(routed_server, monkeypatch):
    client, upstream, service, settings = routed_server
    service._settings_manager.set_settings("org/remote", ModelSettings(is_hidden=True))
    settings.model.hidden_model_policy = "non_admin"
    settings.auth.allow_unauthenticated_inference = True
    monkeypatch.setattr(server._server_state, "api_key", "main-key")
    upstream.responses.append(httpx.Response(200, json={"ok": True}))
    body = {"model": "org/remote", "messages": []}

    anonymous = client.post("/v1/chat/completions", json=body)
    admin = client.post(
        "/v1/chat/completions", json=body, headers={"Authorization": "Bearer main-key"}
    )

    assert (anonymous.status_code, admin.status_code) == (404, 200)
    assert len(upstream.requests) == 1


# ---------------------------------------------------------------------------
# Admin API
# ---------------------------------------------------------------------------


@pytest.fixture
def admin_state(gateway, monkeypatch):
    service = gateway(_provider(), _model(), _Upstream())
    for name, value in {
        "gateway": service,
        "engine_pool": service._pool,
        "settings_manager": service._settings_manager,
        "default_model": "remote",
    }.items():
        monkeypatch.setattr(server._server_state, name, value)
    return service


@pytest.mark.asyncio
async def test_admin_update_keeps_key_and_hides_it(admin_state):
    snapshot = await gateway_routes.update_provider(
        "openai",
        gateway_routes.ProviderUpdateRequest(
            name="OpenAI", api_format="openai", base_url="https://api.example.com/v1"
        ),
    )
    assert snapshot["providers"] == [
        {
            "id": "openai",
            "name": "OpenAI",
            "api_format": "openai",
            "base_url": "https://api.example.com/v1",
            "headers": {},
            "enabled": True,
            "api_key_set": True,
            "api_key_hint": "1234",
        }
    ]
    assert GatewayStore(admin_state.store.path.parent).providers["openai"].api_key == (
        "sk-test-1234"
    )


@pytest.mark.asyncio
async def test_admin_rename_moves_settings_and_default(admin_state):
    manager = admin_state._settings_manager
    manager.set_settings("remote", ModelSettings(temperature=0.2))

    await gateway_routes.update_model("remote", _model(id="renamed"))

    pool = admin_state._pool
    assert pool.get_entry("remote") is None
    assert pool.get_entry("renamed").source_type == "gateway"
    assert manager.get_settings("renamed").temperature == 0.2
    assert not manager.has_settings("remote")
    assert server._server_state.default_model == "renamed"


@pytest.mark.asyncio
async def test_admin_rejects_model_id_of_local_model(admin_state):
    admin_state._pool.register_gateway_model("taken", "llm")
    admin_state._pool._entries["taken"].source_type = "local"
    with pytest.raises(HTTPException) as exc_info:
        await gateway_routes.create_model(_model(id="taken"))
    assert exc_info.value.status_code == 400
