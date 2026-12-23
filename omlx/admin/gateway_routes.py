# SPDX-License-Identifier: Apache-2.0
"""Admin API for gateway providers and gateway models."""

import asyncio

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..gateway.config import (
    ALLOWED_MODEL_TYPES,
    ApiFormat,
    GatewayModelConfig,
    ProviderConfig,
    validate_model_for_provider,
)
from .auth import require_admin
from .routes import _raise_if_alias_taken

router = APIRouter(prefix="/admin", tags=["admin"], dependencies=[Depends(require_admin)])

_store_lock = asyncio.Lock()


class ProviderUpdateRequest(BaseModel):
    """Changes to a provider. An empty api_key keeps the stored key."""

    model_config = ConfigDict(extra="forbid")

    name: str
    api_format: ApiFormat
    base_url: str
    api_key: str = ""
    clear_api_key: bool = False
    headers: dict[str, str] = Field(default_factory=dict)
    enabled: bool = True


def _server_state():
    from ..server import _server_state as state

    if state.gateway is None:
        raise HTTPException(status_code=503, detail="Server not initialized")
    return state


def _provider_view(provider: ProviderConfig) -> dict:
    key = provider.api_key
    view = provider.model_dump(exclude={"api_key"})
    view["api_key_set"] = bool(key)
    view["api_key_hint"] = key[-4:] if len(key) >= 8 else ""
    return view


def _validated(schema, **fields):
    try:
        return schema(**fields)
    except ValidationError as exc:
        raise HTTPException(
            status_code=422,
            detail=exc.errors(include_url=False, include_context=False, include_input=False),
        ) from exc


def _provider(state, provider_id: str) -> ProviderConfig:
    provider = state.gateway.store.providers.get(provider_id)
    if provider is None:
        raise HTTPException(status_code=404, detail=f"Provider not found: {provider_id}")
    return provider


def _check_model(state, model: GatewayModelConfig, *, previous_id: str | None) -> None:
    store = state.gateway.store
    provider = _provider(state, model.provider_id)
    try:
        validate_model_for_provider(model, provider)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if model.id == previous_id:
        return
    entry = state.engine_pool.get_entry(model.id)
    if entry is not None or model.id in store.models:
        raise HTTPException(status_code=400, detail=f"Model ID already exists: {model.id}")
    if model.id in state.settings_manager.get_exposed_profile_model_ids():
        raise HTTPException(
            status_code=400, detail=f"Model ID is used by an exposed profile: {model.id}"
        )
    _raise_if_alias_taken(
        model.id,
        model_id=previous_id or model.id,
        settings_manager=state.settings_manager,
        engine_pool=state.engine_pool,
    )


async def _save(state) -> None:
    await asyncio.to_thread(state.gateway.store.save)


def _snapshot(state) -> dict:
    store = state.gateway.store
    return {
        "providers": [_provider_view(p) for p in store.providers.values()],
        "models": [m.model_dump() for m in store.models.values()],
        "allowed_model_types": {
            fmt: sorted(types) for fmt, types in ALLOWED_MODEL_TYPES.items()
        },
    }


@router.get("/api/gateway")
async def get_gateway() -> dict:
    """List providers (without their keys) and gateway models."""
    return _snapshot(_server_state())


@router.post("/api/gateway/providers")
async def create_provider(provider: ProviderConfig) -> dict:
    """Add a provider."""
    state = _server_state()
    async with _store_lock:
        store = state.gateway.store
        if provider.id in store.providers:
            raise HTTPException(
                status_code=400, detail=f"Provider already exists: {provider.id}"
            )
        store.providers[provider.id] = provider
        await _save(state)
    return _snapshot(state)


@router.put("/api/gateway/providers/{provider_id}")
async def update_provider(provider_id: str, request: ProviderUpdateRequest) -> dict:
    """Change a provider; its models must stay valid for the new format."""
    state = _server_state()
    async with _store_lock:
        store = state.gateway.store
        current = _provider(state, provider_id)
        api_key = "" if request.clear_api_key else request.api_key or current.api_key
        updated = _validated(
            ProviderConfig,
            id=provider_id,
            api_key=api_key,
            **request.model_dump(exclude={"api_key", "clear_api_key"}),
        )
        for model in store.models_of(provider_id):
            try:
                validate_model_for_provider(model, updated)
            except ValueError as exc:
                raise HTTPException(
                    status_code=400, detail=f"Model '{model.id}': {exc}"
                ) from exc
        store.providers[provider_id] = updated
        await _save(state)
    return _snapshot(state)


def _remove_model(state, model_id: str) -> None:
    del state.gateway.store.models[model_id]
    state.engine_pool.unregister_gateway_model(model_id)
    state.settings_manager.delete_settings(model_id)
    if state.default_model == model_id:
        state.default_model = None


@router.delete("/api/gateway/providers/{provider_id}")
async def delete_provider(provider_id: str) -> dict:
    """Remove a provider and every model it serves."""
    state = _server_state()
    async with _store_lock:
        _provider(state, provider_id)
        for model in state.gateway.store.models_of(provider_id):
            _remove_model(state, model.id)
        del state.gateway.store.providers[provider_id]
        await _save(state)
    return _snapshot(state)


@router.get("/api/gateway/providers/{provider_id}/upstream-models")
async def list_upstream_models(provider_id: str) -> dict:
    """List the model IDs the provider reports, to help fill a model form."""
    state = _server_state()
    provider = _provider(state, provider_id)
    return {"models": await state.gateway.list_upstream_models(provider)}


@router.post("/api/gateway/models")
async def create_model(model: GatewayModelConfig) -> dict:
    """Add a gateway model."""
    state = _server_state()
    async with _store_lock:
        _check_model(state, model, previous_id=None)
        state.gateway.store.models[model.id] = model
        state.engine_pool.register_gateway_model(model.id, model.model_type)
        await _save(state)
    return _snapshot(state)


@router.put("/api/gateway/models/{model_id:path}")
async def update_model(model_id: str, model: GatewayModelConfig) -> dict:
    """Replace a gateway model; a new ID carries its per-model settings over."""
    state = _server_state()
    async with _store_lock:
        store = state.gateway.store
        if model_id not in store.models:
            raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")
        _check_model(state, model, previous_id=model_id)
        if model.id != model_id:
            settings = state.settings_manager.get_settings(model_id)
            was_default = state.default_model == model_id
            _remove_model(state, model_id)
            state.settings_manager.set_settings(model.id, settings)
            if was_default:
                state.default_model = model.id
        store.models[model.id] = model
        state.engine_pool.register_gateway_model(model.id, model.model_type)
        await _save(state)
    return _snapshot(state)


@router.delete("/api/gateway/models/{model_id:path}")
async def delete_model(model_id: str) -> dict:
    """Remove a gateway model and its per-model settings."""
    state = _server_state()
    async with _store_lock:
        if model_id not in state.gateway.store.models:
            raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")
        _remove_model(state, model_id)
        await _save(state)
    return _snapshot(state)
