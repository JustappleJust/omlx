# SPDX-License-Identifier: Apache-2.0
"""Gateway providers and models, and their persistent store."""

import json
import logging
import re
from pathlib import Path
from typing import Literal, get_args

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    ValidationError,
    field_validator,
    model_validator,
)

from ..settings import write_private_json

logger = logging.getLogger(__name__)

STORE_VERSION = 1

ApiFormat = Literal["openai", "anthropic", "gemini", "omlx"]
LlmApi = Literal["chat_completions", "responses"]
GatewayModelType = Literal[
    "llm",
    "vlm",
    "embedding",
    "reranker",
    "audio_stt",
    "audio_tts",
    "audio_sts",
    "image",
    "audio_music",
    "decision",
]

_ALL_TYPES = frozenset(get_args(GatewayModelType))
ALLOWED_MODEL_TYPES: dict[str, frozenset[str]] = {
    "anthropic": frozenset({"llm", "vlm"}),
    "gemini": frozenset({"llm", "vlm", "embedding"}),
    "openai": _ALL_TYPES - {"audio_sts", "audio_music", "decision"},
    "omlx": _ALL_TYPES,
}

# Version segments the SDKs append themselves; a pasted base URL often has one.
_VERSION_SUFFIX = {"anthropic": "/v1", "gemini": "/v1beta", "omlx": "/v1"}
_PROVIDER_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


class ProviderConfig(BaseModel):
    """A remote API endpoint that serves gateway models."""

    model_config = ConfigDict(extra="forbid")

    id: str
    name: str = Field(min_length=1, max_length=100)
    api_format: ApiFormat
    base_url: str
    api_key: str = ""
    headers: dict[str, str] = Field(default_factory=dict)
    enabled: bool = True

    @field_validator("id")
    @classmethod
    def _check_id(cls, value: str) -> str:
        if not _PROVIDER_ID.match(value):
            raise ValueError(
                "id must be 1-64 lowercase letters, digits, '-' or '_', "
                "starting with a letter or digit"
            )
        return value

    @field_validator("base_url")
    @classmethod
    def _check_base_url(cls, value: str) -> str:
        value = value.strip().rstrip("/")
        if not value.startswith(("http://", "https://")):
            raise ValueError("base_url must start with http:// or https://")
        return value

    @model_validator(mode="after")
    def _strip_version_suffix(self) -> "ProviderConfig":
        suffix = _VERSION_SUFFIX.get(self.api_format)
        if suffix and self.base_url.endswith(suffix):
            self.base_url = self.base_url[: -len(suffix)]
        return self


class GatewayModelConfig(BaseModel):
    """A model the user exposes locally and serves through a provider."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=200)
    provider_id: str
    upstream_model: str = Field(min_length=1, max_length=300)
    model_type: GatewayModelType = "llm"
    llm_api: LlmApi = "chat_completions"
    enabled: bool = True
    max_output_tokens: int | None = Field(default=None, ge=1)
    forced_params: dict[str, JsonValue] = Field(default_factory=dict)

    @field_validator("id", "upstream_model")
    @classmethod
    def _strip(cls, value: str) -> str:
        value = value.strip()
        if not value or any(ch.isspace() for ch in value):
            raise ValueError("must be non-empty and contain no whitespace")
        return value


def validate_model_for_provider(
    model: GatewayModelConfig, provider: ProviderConfig
) -> None:
    """Raise ValueError when the provider format cannot serve the model type."""
    if model.model_type not in ALLOWED_MODEL_TYPES[provider.api_format]:
        raise ValueError(
            f"A {provider.api_format} provider cannot serve {model.model_type} models"
        )
    if model.llm_api == "responses" and provider.api_format != "openai":
        raise ValueError("llm_api 'responses' needs an openai provider")


class GatewayStore:
    """Providers and gateway models persisted in ``<base>/gateway.json``."""

    def __init__(self, base_path: Path):
        self.path = Path(base_path) / "gateway.json"
        self.providers: dict[str, ProviderConfig] = {}
        self.models: dict[str, GatewayModelConfig] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.error("Could not read %s: %s", self.path, exc)
            return
        for raw in data.get("providers", []):
            try:
                provider = ProviderConfig.model_validate(raw)
            except ValidationError as exc:
                logger.error("Skipping invalid gateway provider %r: %s", raw, exc)
                continue
            self.providers[provider.id] = provider
        for raw in data.get("models", []):
            try:
                model = GatewayModelConfig.model_validate(raw)
                validate_model_for_provider(model, self.providers[model.provider_id])
            except (ValidationError, ValueError, KeyError) as exc:
                logger.error("Skipping invalid gateway model %r: %s", raw, exc)
                continue
            self.models[model.id] = model

    def save(self) -> None:
        """Persist providers and models with owner-only permissions."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        write_private_json(
            self.path,
            {
                "version": STORE_VERSION,
                "providers": [p.model_dump() for p in self.providers.values()],
                "models": [m.model_dump() for m in self.models.values()],
            },
        )

    def models_of(self, provider_id: str) -> list[GatewayModelConfig]:
        """Return the models served by one provider."""
        return [m for m in self.models.values() if m.provider_id == provider_id]
