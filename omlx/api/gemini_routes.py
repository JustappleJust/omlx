# SPDX-License-Identifier: Apache-2.0
"""Stateless Gemini Developer API routes."""

import base64
import json
from itertools import groupby
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Query, Request

from .._version import __version__
from ..exceptions import InvalidRequestError
from .embedding_models import EmbeddingInputItem
from .embedding_utils import normalize_embedding_items
from .gemini_decisions import (
    GeminiDecisionRequest,
    decision_response,
    to_systemone_request,
)
from .gemini_interactions import (
    InteractionRequest,
    InteractionStream,
    interaction_chat_request,
    interaction_response,
)
from .gemini_models import (
    BatchEmbedContentsRequest,
    CountTokensRequest,
    EmbedContentRequest,
    GenerateContentRequest,
)
from .gemini_utils import embed_item, generate_chunk, generate_response, to_chat_request
from .openai_models import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ModelInfo,
    StreamOptions,
)

router = APIRouter(prefix="/v1beta", tags=["Gemini"])


def _model_resource(model: ModelInfo) -> dict:
    methods = []
    if model.model_type in {"llm", "vlm"}:
        methods = ["generateContent", "streamGenerateContent", "countTokens"]
    elif model.model_type == "embedding":
        methods = ["embedContent", "batchEmbedContents"]
    return {
        "name": f"models/{model.id}",
        "baseModelId": model.id,
        "version": __version__,
        "displayName": model.display_name or model.id,
        "supportedGenerationMethods": methods,
    }


@router.get("/models")
async def list_models(
    page_size: Annotated[int, Query(alias="pageSize", gt=0)] = 50,
    page_token: Annotated[str | None, Query(alias="pageToken", max_length=2048)] = None,
) -> dict:
    from .. import server

    models = await server._list_visible_models()
    start = 0
    if page_token is not None:
        try:
            anchor = base64.b64decode(
                page_token, altchars=b"-_", validate=True
            ).decode()
            start = [model.id for model in models].index(anchor) + 1
        except ValueError as exc:
            raise InvalidRequestError(
                "Invalid or expired pageToken.", field="pageToken"
            ) from exc
    end = start + min(page_size, 1000)
    result = {"models": [_model_resource(model) for model in models[start:end]]}
    if end < len(models):
        result["nextPageToken"] = base64.urlsafe_b64encode(
            models[end - 1].id.encode()
        ).decode()
    return result


@router.get("/models/{model:path}")
async def get_model(model: str) -> dict:
    from .. import server

    for visible in await server._list_visible_models():
        if visible.id == model:
            return _model_resource(visible)
    raise HTTPException(status_code=404, detail=f"Model '{model}' not found.")


def _check_model(path_model: str, body_model: str | None) -> None:
    if body_model is not None and body_model.removeprefix("models/") != path_model:
        raise InvalidRequestError(
            "The body model must match the path model.", field="model"
        )


def _chat_request(model: str, request: GenerateContentRequest) -> ChatCompletionRequest:
    _check_model(model, request.model)
    try:
        return to_chat_request(model, request)
    except ValueError as exc:
        raise InvalidRequestError(str(exc), field="contents") from exc


async def _gateway_passthrough(model: str, method: str, http_request: Request):
    """Forward a Gemini request unchanged when a Gemini-speaking provider serves it."""
    from .. import server

    target = server._gateway_target(model, "llm")
    if target is None or target.provider.api_format not in ("gemini", "omlx"):
        return None
    return await server._server_state.gateway.handle_llm(
        target, "gemini", await http_request.json(), http_request, gemini_method=method
    )


def _json(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


class _ChatWireStream:
    def __init__(
        self,
        model: str,
        *,
        sse: bool,
        include_thoughts: bool,
        interaction: InteractionStream | None = None,
    ) -> None:
        self.model = model
        self.sse = sse
        self.include_thoughts = include_thoughts
        self.interaction = interaction
        self.started = False
        self.failed = False
        self.array_started = False

    def _frame(self, payload: dict) -> str:
        encoded = _json(payload)
        if not self.sse:
            prefix = "," if self.array_started else "["
            self.array_started = True
            return prefix + encoded
        if self.interaction is not None:
            return f"event: {payload['event_type']}\ndata: {encoded}\n\n"
        return f"data: {encoded}\n\n"

    def __call__(self, event: ChatCompletionChunk | dict | None) -> str:
        prefix = ""
        if self.interaction is not None and not self.started:
            self.started = True
            prefix = self._frame(self.interaction.start())
        if event is None:
            if not self.sse:
                return "]" if self.array_started else "[]"
            if self.interaction is not None and not self.failed:
                return prefix + "".join(map(self._frame, self.interaction.finish()))
            return prefix
        if isinstance(event, dict):
            self.failed = True
            if self.interaction is not None:
                error = event["error"]
                event = {
                    "event_type": "error",
                    "error": {"code": error["status"], "message": error["message"]},
                }
            return prefix + self._frame(event)
        payload = generate_chunk(
            self.model, event, include_thoughts=self.include_thoughts
        )
        if payload is None:
            return prefix
        if self.interaction is not None:
            return prefix + "".join(map(self._frame, self.interaction.push(payload)))
        return self._frame(payload)


@router.post("/models/{model:path}:generateContent")
async def generate_content(
    model: str, request: GenerateContentRequest, http_request: Request
):
    from .. import server

    forwarded = await _gateway_passthrough(model, "generateContent", http_request)
    if forwarded is not None:
        return forwarded
    chat = _chat_request(model, request)
    config = request.generation_config
    thoughts = bool(
        config and config.thinking_config and config.thinking_config.include_thoughts
    )

    def format_response(response: ChatCompletionResponse) -> str:
        return _json(generate_response(model, response, include_thoughts=thoughts))

    return await server._serve_chat_completion(
        chat, http_request, response_formatter=format_response
    )


@router.post("/models/{model:path}:streamGenerateContent")
async def stream_generate_content(
    model: str,
    request: GenerateContentRequest,
    http_request: Request,
    alt: Literal["json", "sse"] = "json",
):
    from .. import server

    forwarded = await _gateway_passthrough(model, "streamGenerateContent", http_request)
    if forwarded is not None:
        return forwarded
    chat = _chat_request(model, request)
    chat.stream = True
    config = request.generation_config
    thoughts = bool(
        config and config.thinking_config and config.thinking_config.include_thoughts
    )
    return await server._serve_chat_completion(
        chat,
        http_request,
        stream_formatter=_ChatWireStream(
            model, sse=alt == "sse", include_thoughts=thoughts
        ),
        stream_media_type="text/event-stream" if alt == "sse" else "application/json",
    )


@router.post("/models/{model:path}:countTokens", response_model=None)
async def count_tokens(model: str, request: CountTokensRequest, http_request: Request):
    from .. import server

    forwarded = await _gateway_passthrough(model, "countTokens", http_request)
    if forwarded is not None:
        return forwarded
    generation = request.generate_content_request
    if generation is None:
        generation = GenerateContentRequest(contents=request.contents)
    return await server._serve_chat_completion(
        _chat_request(model, generation), http_request, count_only=True
    )


async def _embed(
    model: str,
    requests: list[EmbedContentRequest],
    http_request: Request,
    *,
    batch: bool,
):
    from .. import server

    target = server._gateway_target(model, "embedding")
    if target is not None:
        return await server._server_state.gateway.handle_gemini_embeddings(
            target, await http_request.json(), batch=batch
        )
    server._check_embedding_inference_available()
    items = []
    for request in requests:
        _check_model(model, request.model)
        try:
            item = embed_item(request.content)
        except ValueError as exc:
            raise InvalidRequestError(str(exc), field="content") from exc
        items.append(EmbeddingInputItem(text=item) if isinstance(item, str) else item)
    inputs = normalize_embedding_items(items)
    max_length = server.get_embedding_max_length(model)
    await server.get_embedding_engine(model)

    async def build_embeddings() -> str:
        embeddings = []
        total_tokens = 0
        for truncate, group in groupby(
            zip(requests, inputs, strict=True),
            lambda pair: pair[0].auto_truncate is not False,
        ):
            pairs = list(group)
            outputs = await server._run_embedding_batch(
                model, [item for _, item in pairs], max_length, truncate
            )
            total_tokens += outputs.total_tokens
            for (request, _), vector in zip(pairs, outputs.embeddings, strict=True):
                size = request.output_dimensionality
                if size is not None:
                    if size > len(vector):
                        raise InvalidRequestError(
                            "outputDimensionality exceeds the model's embedding size.",
                            field="outputDimensionality",
                        )
                    vector = vector[:size]
                embeddings.append({"values": vector, "shape": [len(vector)]})
        result = {"embeddings": embeddings} if batch else {"embedding": embeddings[0]}
        result["usageMetadata"] = {"promptTokenCount": total_tokens}
        return _json(result)

    return await server._json_response_or_keepalive(
        http_request, build_embeddings(), gemini=True
    )


@router.post("/models/{model:path}:embedContent")
async def embed_content(
    model: str, request: EmbedContentRequest, http_request: Request
):
    return await _embed(model, [request], http_request, batch=False)


@router.post("/models/{model:path}:batchEmbedContents")
async def batch_embed_contents(
    model: str, request: BatchEmbedContentsRequest, http_request: Request
):
    return await _embed(model, request.requests, http_request, batch=True)


@router.post("/interactions")
async def create_interaction(request: InteractionRequest, http_request: Request):
    from .. import server

    try:
        chat = interaction_chat_request(request)
    except ValueError as exc:
        raise InvalidRequestError(str(exc), field="input") from exc
    if chat.stream:
        chat.stream_options = StreamOptions(include_usage=True)
        return await server._serve_chat_completion(
            chat,
            http_request,
            stream_formatter=_ChatWireStream(
                chat.model,
                sse=True,
                include_thoughts=request.include_thoughts,
                interaction=InteractionStream(
                    chat.model, include_thoughts=request.include_thoughts
                ),
            ),
        )

    def format_response(response: ChatCompletionResponse) -> str:
        return _json(
            interaction_response(
                chat.model,
                generate_response(
                    chat.model, response, include_thoughts=request.include_thoughts
                ),
                include_thoughts=request.include_thoughts,
            )
        )

    return await server._serve_chat_completion(
        chat, http_request, response_formatter=format_response
    )


@router.post("/decisions")
async def create_decision(request: GeminiDecisionRequest, http_request: Request):
    from .. import server

    target = server._gateway_target(request.model, "decision")
    if target is not None:
        return await server._server_state.gateway.forward_json(
            target, "decisions", await http_request.json(), path="/v1beta/decisions"
        )
    return await server._serve_systemone(
        to_systemone_request(request),
        http_request,
        response_formatter=lambda result: decision_response(request, result),
    )
