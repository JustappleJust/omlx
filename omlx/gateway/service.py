# SPDX-License-Identifier: Apache-2.0
"""Routing and forwarding of requests for gateway models."""

import json
import logging
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Literal
from urllib.parse import urlparse

import httpx
from fastapi import HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.datastructures import UploadFile

from ..api.gemini_errors import gemini_error_body
from ..api.openai_models import ChatCompletionChunk, ChatCompletionResponse
from ..server_metrics import get_server_metrics
from .client import GatewayClients, model_ids, models_path
from .config import GatewayModelConfig, GatewayStore, ProviderConfig
from .formats import anthropic, embeddings, gemini, openai_chat, responses
from .hub import GatewayUpstreamError, HubEvent, HubResponse, Usage
from .sse import SSEParser

logger = logging.getLogger(__name__)

# Request formats that arrive at this server for an LLM.
Inbound = Literal["openai_chat", "anthropic", "responses", "gemini", "completions"]
# Endpoint families, each served by a fixed set of model types.
Endpoint = Literal[
    "llm",
    "embedding",
    "reranker",
    "audio_stt",
    "audio_tts",
    "audio_sts",
    "image",
    "audio_music",
    "decision",
]
_ENDPOINT_TYPES: dict[str, frozenset[str]] = {
    "llm": frozenset({"llm", "vlm"}),
    "decision": frozenset({"decision", "llm", "vlm"}),
}
# Paths relative to an OpenAI-style base URL (which already ends in /v1).
_FORWARD_PATHS = {
    "embeddings": "/embeddings",
    "rerank": "/rerank",
    "speech": "/audio/speech",
    "transcriptions": "/audio/transcriptions",
    "process": "/audio/process",
    "images_generations": "/images/generations",
    "images_edits": "/images/edits",
    "music": "/audio/music",
    "decisions": "/decisions",
    "systemone": "/systemone",
}
_OMLX_ONLY_PATHS = frozenset({"process", "music", "decisions", "systemone"})
_SAMPLING_FIELDS = {
    "hub": ("temperature", "top_p", "top_k", "presence_penalty"),
    "openai_chat": ("temperature", "top_p", "presence_penalty"),
    "completions": ("temperature", "top_p", "presence_penalty"),
    "responses": ("temperature", "top_p"),
    "anthropic": ("temperature", "top_p", "top_k"),
}
_GEMINI_SAMPLING = {
    "temperature": "temperature",
    "top_p": "topP",
    "top_k": "topK",
    "presence_penalty": "presencePenalty",
}
_DECODERS = {
    "openai_chat": openai_chat.StreamDecoder,
    "completions": openai_chat.StreamDecoder,
    "responses": responses.StreamDecoder,
    "anthropic": anthropic.StreamDecoder,
    "gemini": gemini.StreamDecoder,
}


@dataclass
class GatewayTarget:
    """A gateway model and the provider that serves it."""

    model: GatewayModelConfig
    provider: ProviderConfig


def deep_merge(target: dict, forced: dict) -> None:
    """Merge forced values into a request body; a None value removes the key."""
    for key, value in forced.items():
        if value is None:
            target.pop(key, None)
        elif isinstance(value, dict) and isinstance(target.get(key), dict):
            deep_merge(target[key], value)
        else:
            target[key] = value


def clamp_output_tokens(
    container: dict, fields: tuple[str, ...], cap: int | None, default: int | None
) -> None:
    """Cap every output-token field present, or set the default when none is."""
    present = [f for f in fields if container.get(f) is not None]
    if present:
        if cap is not None:
            for field in present:
                container[field] = min(container[field], cap)
        return
    value = default if default is not None else cap
    if value is not None:
        container[fields[0]] = min(value, cap) if cap is not None else value


def _error_message(body: bytes) -> str:
    try:
        data = json.loads(body)
    except ValueError:
        return body.decode("utf-8", "replace")[:500] or "upstream error"
    error = data.get("error") if isinstance(data, dict) else None
    if isinstance(error, dict) and error.get("message"):
        return str(error["message"])
    if isinstance(error, str):
        return error
    if isinstance(data, dict) and data.get("detail"):
        return str(data["detail"])
    return json.dumps(data)[:500]


def _usage_of(kind: str, data: dict) -> Usage:
    if kind in ("openai_chat", "completions"):
        return openai_chat.parse_usage(data.get("usage"))
    if kind == "responses":
        return responses.parse_usage(data.get("usage"))
    if kind == "anthropic":
        return anthropic.parse_usage(data.get("usage"))
    return gemini.parse_usage(data.get("usageMetadata"))


class _FormatterEncoder:
    """Feed hub events to the stream formatter of the Gemini routes."""

    def __init__(self, model: str, formatter: Callable) -> None:
        self._builder = openai_chat.ChunkBuilder(model, include_usage=True)
        self._formatter = formatter

    def start(self) -> str:
        return ""

    def encode(self, event: HubEvent) -> str:
        chunk = self._builder.build(event)
        if chunk is None:
            return ""
        return self._formatter(ChatCompletionChunk.model_validate(chunk))

    def close(self) -> str:
        return self._formatter(None)

    def error(self, status_code: int, message: str) -> str:
        return self._formatter(gemini_error_body(message, status_code))


class GatewayService:
    """Serves gateway models: routing, overrides, forwarding and conversion."""

    def __init__(
        self,
        store: GatewayStore,
        pool,
        settings_manager,
        *,
        resolve_model_id: Callable[[str], str],
        check_model_access: Callable[[str], None],
        fallback_model: Callable[[], str | None],
        default_max_tokens: Callable[[], int],
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.store = store
        self._pool = pool
        self._settings_manager = settings_manager
        self._resolve = resolve_model_id
        self._check_access = check_model_access
        self._fallback_model = fallback_model
        self._default_max_tokens = default_max_tokens
        self._clients = GatewayClients(transport)

    # -- registry ---------------------------------------------------------

    def register_all(self) -> None:
        """Add every stored gateway model to the engine pool."""
        for model in self.store.models.values():
            try:
                self._pool.register_gateway_model(model.id, model.model_type)
            except ValueError as exc:
                logger.warning("Gateway model not registered: %s", exc)

    def target(self, model_id: str) -> GatewayTarget | None:
        """Return the stored gateway model with this pool ID."""
        model = self.store.models.get(model_id)
        if model is None:
            return None
        return GatewayTarget(model, self.store.providers[model.provider_id])

    def is_available(self, model_id: str) -> bool:
        """Whether the gateway model and its provider are both enabled."""
        target = self.target(model_id)
        return target is not None and target.model.enabled and target.provider.enabled

    async def close(self) -> None:
        """Close all provider connections."""
        await self._clients.close()

    # -- routing ----------------------------------------------------------

    def match(self, model: str | None, endpoint: Endpoint) -> GatewayTarget | None:
        """Return the gateway target for a requested model, or None if local.

        Raises HTTPException when the model is a gateway model that cannot
        serve this request.
        """
        if not model:
            return None
        resolved = self._resolve(model)
        entry = self._pool.get_entry(resolved)
        if entry is None and endpoint == "llm":
            fallback = self._fallback_model()
            if fallback is not None:
                resolved = fallback
                entry = self._pool.get_entry(fallback)
        if entry is None or entry.source_type != "gateway":
            return None
        target = self.target(resolved)
        self._check_access(resolved)
        if not (target.model.enabled and target.provider.enabled):
            raise HTTPException(
                status_code=403, detail=f"Gateway model '{model}' is disabled"
            )
        allowed = _ENDPOINT_TYPES.get(endpoint, frozenset({endpoint}))
        if target.model.model_type not in allowed:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Model '{model}' is a {target.model.model_type} model and "
                    "cannot serve this endpoint"
                ),
            )
        if endpoint == "decision" and target.provider.api_format != "omlx":
            raise HTTPException(
                status_code=400,
                detail="Decisions need a gateway model on an oMLX provider",
            )
        return target

    # -- transport --------------------------------------------------------

    async def _send(
        self, target: GatewayTarget, path: str, **kwargs
    ) -> httpx.Response:
        client = self._clients.get(target.provider)
        request = client.build_request("POST", path, **kwargs)
        try:
            return await client.send(request, stream=True)
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Gateway provider '{target.provider.name}' is unreachable: {exc}",
            ) from exc

    async def _read_json(self, upstream: httpx.Response) -> dict:
        body = await upstream.aread()
        await upstream.aclose()
        if upstream.status_code >= 400:
            raise HTTPException(
                status_code=upstream.status_code, detail=_error_message(body)
            )
        return json.loads(body)

    def _record(self, target: GatewayTarget, usage: Usage | None, started: float) -> None:
        if usage is None:
            return
        get_server_metrics().record_request_complete(
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            cached_tokens=usage.cached_tokens,
            model_id=target.model.id,
            request_duration=time.perf_counter() - started,
        )

    async def _relay(
        self,
        target: GatewayTarget,
        upstream: httpx.Response,
        *,
        stream: bool,
        usage_kind: str | None,
        started: float,
    ) -> Response:
        """Return the upstream response unchanged, recording usage on the way."""
        media_type = upstream.headers.get("content-type", "application/json")
        if upstream.status_code >= 400 or not stream:
            body = await upstream.aread()
            await upstream.aclose()
            if upstream.status_code < 400 and usage_kind is not None:
                try:
                    usage = _usage_of(usage_kind, json.loads(body))
                except (ValueError, AttributeError) as exc:
                    logger.debug("No usage in provider response: %s", exc)
                else:
                    self._record(target, usage, started)
            return Response(body, status_code=upstream.status_code, media_type=media_type)

        async def relay() -> AsyncIterator[bytes]:
            decoder = _DECODERS[usage_kind]() if usage_kind else None
            parser = SSEParser()
            usage = None
            try:
                async for chunk in upstream.aiter_bytes():
                    yield chunk
                    if decoder is None:
                        continue
                    try:
                        for event, data in parser.feed(chunk):
                            for hub_event in decoder.feed(event, data):
                                if isinstance(hub_event, Usage):
                                    usage = hub_event
                    except (GatewayUpstreamError, ValueError, KeyError) as exc:
                        # The bytes still reach the client; only metrics stop.
                        logger.debug("Stopped reading usage from stream: %s", exc)
                        decoder = None
                if decoder is not None:
                    usage = next(
                        (e for e in decoder.close() if isinstance(e, Usage)), usage
                    )
            finally:
                await upstream.aclose()
                self._record(target, usage, started)

        return StreamingResponse(
            relay(), status_code=upstream.status_code, media_type=media_type
        )

    # -- overrides --------------------------------------------------------

    def _settings(self, target: GatewayTarget):
        return self._settings_manager.get_settings(target.model.id)

    def _token_field(self, target: GatewayTarget) -> str:
        # The OpenAI API rejects max_tokens on reasoning models.
        if urlparse(target.provider.base_url).hostname == "api.openai.com":
            return "max_completion_tokens"
        return "max_tokens"

    def _apply_overrides(self, target: GatewayTarget, kind: str, body: dict) -> None:
        """Apply sampling defaults and the output cap to a body in `kind` format."""
        settings = self._settings(target)
        cap = target.model.max_output_tokens
        if kind == "gemini":
            config = body.setdefault("generationConfig", {})
            for source, field in _GEMINI_SAMPLING.items():
                value = getattr(settings, source)
                if config.get(field) is None and value is not None:
                    config[field] = value
            clamp_output_tokens(config, ("maxOutputTokens",), cap, settings.max_tokens)
            return
        for field in _SAMPLING_FIELDS.get(kind, ()):
            value = getattr(settings, field)
            if body.get(field) is None and value is not None:
                body[field] = value
        if kind == "responses":
            fields: tuple[str, ...] = ("max_output_tokens",)
        elif kind == "openai_chat":
            primary = self._token_field(target)
            fields = (primary, *({"max_tokens", "max_completion_tokens"} - {primary}))
        elif kind == "hub":
            fields = ("max_tokens", "max_completion_tokens")
        elif kind in ("anthropic", "completions"):
            fields = ("max_tokens",)
        else:
            return
        clamp_output_tokens(body, fields, cap, settings.max_tokens)

    def _anthropic_default_max_tokens(self, target: GatewayTarget) -> int:
        settings = self._settings(target)
        return (
            settings.max_tokens
            or target.model.max_output_tokens
            or self._default_max_tokens()
        )

    # -- LLM requests -----------------------------------------------------

    def _upstream_kind(self, target: GatewayTarget) -> str:
        fmt = target.provider.api_format
        if fmt == "openai":
            return "responses" if target.model.llm_api == "responses" else "openai_chat"
        return fmt

    def _llm_path(self, target: GatewayTarget, kind: str, *, stream: bool) -> tuple[str, dict]:
        prefix = "" if target.provider.api_format == "openai" else "/v1"
        if kind == "gemini":
            method = "streamGenerateContent" if stream else "generateContent"
            params = {"alt": "sse"} if stream else {}
            return f"/v1beta/models/{target.model.upstream_model}:{method}", params
        return {
            "openai_chat": f"{prefix}/chat/completions",
            "completions": f"{prefix}/completions",
            "responses": f"{prefix}/responses",
            "anthropic": "/v1/messages",
        }[kind], {}

    async def handle_llm(
        self,
        target: GatewayTarget,
        inbound: Inbound,
        body: dict,
        http_request: Request,
        *,
        gemini_method: str | None = None,
    ) -> Response:
        """Serve an LLM request that arrived in the `inbound` format."""
        started = time.perf_counter()
        upstream_kind = self._upstream_kind(target)
        legacy_completions = (
            inbound == "completions" and target.provider.api_format == "openai"
        )
        if upstream_kind in (inbound, "omlx") or legacy_completions:
            return await self._passthrough_llm(
                target, inbound, body, http_request, gemini_method, started
            )
        if inbound == "completions":
            raise HTTPException(
                status_code=400,
                detail="/v1/completions needs a gateway model on an OpenAI or oMLX provider",
            )
        requested = body.get("model") or target.model.id
        try:
            if inbound == "anthropic":
                hub = anthropic.hub_request(body)
            elif inbound == "responses":
                hub = responses.hub_request(body)
            else:
                hub = dict(body)
        except (KeyError, TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=f"Invalid request: {exc}") from exc
        stream = bool(body.get("stream"))
        if inbound == "anthropic":
            encoder = anthropic.StreamEncoder(requested)
            render = anthropic.render_response
        elif inbound == "responses":
            encoder = responses.StreamEncoder(requested)
            render = responses.render_response
        else:
            include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
            encoder = openai_chat.StreamEncoder(requested, include_usage=include_usage)
            render = openai_chat.render_response
        result = await self._converted(target, hub, stream=stream, started=started)
        if isinstance(result, HubResponse):
            return JSONResponse(render(result, requested))
        return StreamingResponse(
            self._pump(target, result, encoder, started),
            media_type="text/event-stream",
        )

    async def serve_hub(
        self,
        target: GatewayTarget,
        hub: dict,
        *,
        response_formatter: Callable[[ChatCompletionResponse], str] | None,
        stream_formatter: Callable,
        stream_media_type: str,
    ) -> Response:
        """Serve a request the Gemini routes already converted to a hub request."""
        started = time.perf_counter()
        requested = hub["model"]
        stream = bool(hub.get("stream"))
        result = await self._converted(target, hub, stream=stream, started=started)
        if isinstance(result, HubResponse):
            response = ChatCompletionResponse.model_validate(
                openai_chat.render_response(result, requested)
            )
            return Response(response_formatter(response), media_type="application/json")
        return StreamingResponse(
            self._pump(target, result, _FormatterEncoder(requested, stream_formatter), started),
            media_type=stream_media_type,
        )

    async def _passthrough_llm(
        self,
        target: GatewayTarget,
        inbound: Inbound,
        body: dict,
        http_request: Request,
        gemini_method: str | None,
        started: float,
    ) -> Response:
        body = dict(body)
        headers = {}
        if inbound == "gemini":
            body.pop("model", None)
            stream = gemini_method == "streamGenerateContent"
            path = f"/v1beta/models/{target.model.upstream_model}:{gemini_method}"
            params = dict(http_request.query_params)
            params.pop("key", None)
        else:
            body["model"] = target.model.upstream_model
            stream = bool(body.get("stream"))
            path, params = self._llm_path(target, inbound, stream=stream)
        if inbound == "anthropic" and http_request.headers.get("anthropic-beta"):
            headers["anthropic-beta"] = http_request.headers["anthropic-beta"]
        self._apply_overrides(target, inbound, body)
        deep_merge(body, target.model.forced_params)
        upstream = await self._send(
            target, path, json=body, params=params, headers=headers
        )
        sse = inbound != "gemini" or params.get("alt") == "sse"
        counts_usage = gemini_method != "countTokens" and (sse or not stream)
        return await self._relay(
            target,
            upstream,
            stream=stream,
            usage_kind=inbound if counts_usage else None,
            started=started,
        )

    async def _converted(
        self, target: GatewayTarget, hub: dict, *, stream: bool, started: float
    ) -> HubResponse | tuple[httpx.Response, object]:
        """Send a hub request upstream in the provider's format."""
        kind = self._upstream_kind(target)
        if kind == "omlx":
            kind = "openai_chat"
        hub = dict(hub)
        self._apply_overrides(target, "hub", hub)
        model = target.model.upstream_model
        try:
            if kind == "anthropic":
                body = anthropic.upstream_request(
                    hub,
                    model,
                    stream=stream,
                    default_max_tokens=self._anthropic_default_max_tokens(target),
                )
            elif kind == "responses":
                body = responses.upstream_request(hub, model, stream=stream)
            elif kind == "gemini":
                body = gemini.upstream_request(hub)
            else:
                body = openai_chat.upstream_request(
                    hub, model, stream=stream, token_field=self._token_field(target)
                )
        except (KeyError, TypeError, ValueError) as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Request cannot be converted for this provider: {exc}",
            ) from exc
        deep_merge(body, target.model.forced_params)
        path, params = self._llm_path(target, kind, stream=stream)
        upstream = await self._send(target, path, json=body, params=params)
        if not stream:
            data = await self._read_json(upstream)
            parse = {
                "anthropic": anthropic.parse_response,
                "responses": responses.parse_response,
                "gemini": gemini.parse_response,
                "openai_chat": openai_chat.parse_response,
            }[kind]
            try:
                result = parse(data)
            except (GatewayUpstreamError, KeyError, IndexError, TypeError) as exc:
                raise HTTPException(
                    status_code=502, detail=f"Unexpected provider response: {exc}"
                ) from exc
            self._record(target, result.usage, started)
            return result
        if upstream.status_code >= 400:
            await self._read_json(upstream)
        return upstream, _DECODERS[kind]()

    async def _pump(
        self,
        target: GatewayTarget,
        upstream_and_decoder: tuple[httpx.Response, object],
        encoder,
        started: float,
    ) -> AsyncIterator[str]:
        upstream, decoder = upstream_and_decoder
        parser = SSEParser()
        usage: Usage | None = None
        try:
            yield encoder.start()
            try:
                async for chunk in upstream.aiter_bytes():
                    for event, data in parser.feed(chunk):
                        for hub_event in decoder.feed(event, data):
                            if isinstance(hub_event, Usage):
                                usage = hub_event
                            elif out := encoder.encode(hub_event):
                                yield out
                for event, data in parser.close():
                    for hub_event in decoder.feed(event, data):
                        if isinstance(hub_event, Usage):
                            usage = hub_event
                        elif out := encoder.encode(hub_event):
                            yield out
                for hub_event in decoder.close():
                    if isinstance(hub_event, Usage):
                        usage = hub_event
                    elif out := encoder.encode(hub_event):
                        yield out
                if usage is not None and (out := encoder.encode(usage)):
                    yield out
                yield encoder.close()
            except GatewayUpstreamError as exc:
                yield encoder.error(exc.status_code, exc.message)
            except (httpx.HTTPError, ValueError, KeyError) as exc:
                yield encoder.error(502, f"Gateway stream failed: {exc}")
        finally:
            await upstream.aclose()
            self._record(target, usage, started)

    async def count_anthropic_tokens(self, target: GatewayTarget, body: dict) -> Response:
        """Serve /v1/messages/count_tokens for a gateway model."""
        kind = self._upstream_kind(target)
        body = dict(body, model=target.model.upstream_model)
        if kind in ("anthropic", "omlx"):
            upstream = await self._send(target, "/v1/messages/count_tokens", json=body)
            return await self._relay(
                target, upstream, stream=False, usage_kind=None, started=time.perf_counter()
            )
        if kind != "gemini":
            raise HTTPException(
                status_code=400,
                detail="Token counting needs a gateway model on an Anthropic, Gemini or oMLX provider",
            )
        try:
            request = gemini.upstream_request(anthropic.hub_request(body))
        except (KeyError, TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=f"Invalid request: {exc}") from exc
        request["model"] = f"models/{target.model.upstream_model}"
        upstream = await self._send(
            target,
            f"/v1beta/models/{target.model.upstream_model}:countTokens",
            json={"generateContentRequest": request},
        )
        data = await self._read_json(upstream)
        return JSONResponse({"input_tokens": data.get("totalTokens") or 0})

    # -- embeddings -------------------------------------------------------

    async def handle_openai_embeddings(self, target: GatewayTarget, body: dict) -> Response:
        """Serve /v1/embeddings for a gateway model."""
        started = time.perf_counter()
        if target.provider.api_format != "gemini":
            return await self.forward_json(target, "embeddings", body)
        try:
            request = embeddings.openai_to_gemini_request(
                body, target.model.upstream_model
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        upstream = await self._send(
            target,
            f"/v1beta/models/{target.model.upstream_model}:batchEmbedContents",
            json=request,
        )
        data = await self._read_json(upstream)
        self._record(target, gemini.parse_usage(data.get("usageMetadata")), started)
        return JSONResponse(
            embeddings.gemini_to_openai_response(
                data, body.get("model") or target.model.id, body.get("encoding_format")
            )
        )

    async def handle_gemini_embeddings(
        self, target: GatewayTarget, body: dict, *, batch: bool
    ) -> Response:
        """Serve Gemini embedContent and batchEmbedContents for a gateway model."""
        started = time.perf_counter()
        model = target.model.upstream_model
        method = "batchEmbedContents" if batch else "embedContent"
        if target.provider.api_format in ("gemini", "omlx"):
            body = dict(body)
            if batch:
                body["requests"] = [
                    {**r, "model": f"models/{model}"} for r in body.get("requests") or []
                ]
            else:
                body.pop("model", None)
            upstream = await self._send(
                target, f"/v1beta/models/{model}:{method}", json=body
            )
            return await self._relay(
                target, upstream, stream=False, usage_kind="gemini", started=started
            )
        requests = body.get("requests") if batch else [body]
        try:
            request = embeddings.gemini_to_openai_request(requests or [], model)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        upstream = await self._send(target, "/embeddings", json=request)
        data = await self._read_json(upstream)
        self._record(target, openai_chat.parse_usage(data.get("usage")), started)
        return JSONResponse(embeddings.openai_to_gemini_response(data, batch=batch))

    # -- other endpoints --------------------------------------------------

    def _forward_path(self, target: GatewayTarget, kind: str) -> str:
        if kind in _OMLX_ONLY_PATHS and target.provider.api_format != "omlx":
            raise HTTPException(
                status_code=400,
                detail="This endpoint needs a gateway model on an oMLX provider",
            )
        prefix = "" if target.provider.api_format == "openai" else "/v1"
        return prefix + _FORWARD_PATHS[kind]

    async def forward_json(
        self, target: GatewayTarget, kind: str, body: dict, *, path: str | None = None
    ) -> Response:
        """Forward a JSON request unchanged except for the model name."""
        started = time.perf_counter()
        path = path or self._forward_path(target, kind)
        body = dict(body, model=target.model.upstream_model)
        deep_merge(body, target.model.forced_params)
        upstream = await self._send(target, path, json=body)
        return await self._relay(
            target, upstream, stream=True, usage_kind=None, started=started
        )

    async def forward_form(
        self, target: GatewayTarget, kind: str, http_request: Request
    ) -> Response:
        """Forward a multipart request unchanged except for the model name."""
        started = time.perf_counter()
        path = self._forward_path(target, kind)
        form = await http_request.form()
        data: dict[str, list[str]] = {}
        files = []
        for key, value in form.multi_items():
            if isinstance(value, UploadFile):
                await value.seek(0)
                files.append(
                    (key, (value.filename, await value.read(), value.content_type))
                )
            elif key != "model":
                data.setdefault(key, []).append(value)
        data["model"] = [target.model.upstream_model]
        for key, forced in target.model.forced_params.items():
            if forced is None:
                data.pop(key, None)
            else:
                data[key] = [forced if isinstance(forced, str) else json.dumps(forced)]
        upstream = await self._send(target, path, data=data, files=files)
        return await self._relay(
            target, upstream, stream=True, usage_kind=None, started=started
        )

    # -- provider tools ---------------------------------------------------

    async def list_upstream_models(self, provider: ProviderConfig) -> list[str]:
        """List the model IDs a provider reports."""
        client = self._clients.get(provider)
        try:
            response = await client.get(models_path(provider), timeout=20.0)
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=502, detail=f"Provider is unreachable: {exc}"
            ) from exc
        if response.status_code >= 400:
            raise HTTPException(
                status_code=502,
                detail=f"Provider returned {response.status_code}: "
                f"{_error_message(response.content)}",
            )
        try:
            return model_ids(provider, response.json())
        except (KeyError, TypeError, ValueError) as exc:
            raise HTTPException(
                status_code=502, detail=f"Unexpected model list from provider: {exc}"
            ) from exc
