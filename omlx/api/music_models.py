# SPDX-License-Identifier: Apache-2.0
"""Request / response models for ``/v1/audio/music``."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator


class MusicGenerationRequest(BaseModel):
    model: str
    style: str = Field(default="", max_length=4000)
    prompt: str | None = Field(default=None, max_length=4000)
    lyrics: str = Field(default="", max_length=20000)
    score: str = Field(default="", max_length=60000)
    cot: Literal["off", "melody", "full"] | None = None
    seed: int | None = Field(default=None, ge=0, lt=2**63)
    cfg_scale: float | None = Field(default=None, ge=0, le=20)
    max_seconds: float | None = Field(default=None, gt=0, le=360)
    ode_steps: int | None = Field(default=None, ge=1, le=128)
    response_format: Literal["wav", "json"] = "wav"
    stream: bool = False

    @model_validator(mode="after")
    def _resolve_style(self) -> MusicGenerationRequest:
        if not self.style and self.prompt:
            self.style = self.prompt
        if not self.style.strip():
            raise ValueError("'style' (or 'prompt') must not be empty")
        if self.score and self.cot == "off":
            raise ValueError("a supplied score needs cot 'melody' or 'full'")
        return self


class MusicGenerationResponse(BaseModel):
    model: str
    audio: str  # base64 WAV
    audio_format: Literal["wav"] = "wav"
    sample_rate: int
    seconds: float
    seed: int
    score: str
    timings: dict
    tokens: dict
