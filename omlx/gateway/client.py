# SPDX-License-Identifier: Apache-2.0
"""HTTP clients for gateway providers."""

import httpx

from .config import ProviderConfig

# read=3600 covers a long prefill before the first byte of a remote stream.
TIMEOUT = httpx.Timeout(connect=15.0, read=3600.0, write=120.0, pool=30.0)
ANTHROPIC_VERSION = "2023-06-01"


def auth_headers(provider: ProviderConfig) -> dict[str, str]:
    """Return the headers that authenticate requests to the provider."""
    headers: dict[str, str] = {}
    key = provider.api_key
    if provider.api_format == "anthropic":
        headers["anthropic-version"] = ANTHROPIC_VERSION
        if key:
            headers["x-api-key"] = key
    elif provider.api_format == "gemini":
        if key:
            headers["x-goog-api-key"] = key
    elif key:
        headers["Authorization"] = f"Bearer {key}"
    return {**headers, **provider.headers}


def models_path(provider: ProviderConfig) -> str:
    """Return the provider's model-listing path."""
    return {
        "openai": "/models",
        "anthropic": "/v1/models",
        "gemini": "/v1beta/models",
        "omlx": "/v1/models",
    }[provider.api_format]


def model_ids(provider: ProviderConfig, data: dict) -> list[str]:
    """Extract model IDs from a provider's model-listing response."""
    if provider.api_format == "gemini":
        return sorted(
            m["name"].removeprefix("models/") for m in data.get("models") or []
        )
    return sorted(m["id"] for m in data.get("data") or [])


class GatewayClients:
    """One pooled HTTP client per provider, rebuilt when its config changes."""

    def __init__(self, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self._transport = transport
        self._clients: dict[str, tuple[ProviderConfig, httpx.AsyncClient]] = {}
        # Replaced clients stay open so requests streaming through them finish.
        self._retired: list[httpx.AsyncClient] = []

    def get(self, provider: ProviderConfig) -> httpx.AsyncClient:
        """Return the client for the provider's current configuration."""
        cached = self._clients.get(provider.id)
        if cached is not None and cached[0] == provider:
            return cached[1]
        client = httpx.AsyncClient(
            base_url=provider.base_url,
            headers=auth_headers(provider),
            timeout=TIMEOUT,
            transport=self._transport,
        )
        self._clients[provider.id] = (provider.model_copy(), client)
        if cached is not None:
            self._retired.append(cached[1])
        return client

    async def close(self) -> None:
        """Close every client."""
        clients = [c for _, c in self._clients.values()] + self._retired
        self._clients.clear()
        self._retired = []
        for client in clients:
            await client.aclose()
