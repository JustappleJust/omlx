# SPDX-License-Identifier: Apache-2.0
"""Music-generation model adapter interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from . import DEFAULT_MUSIC_QUANTIZE

# progress(stage, done, total)
ProgressFn = Callable[[str, int, int], None]

QUANTIZE_CHOICES = ("bf16", "ar8", "int8")


class MusicGenerationCancelledError(Exception):
    pass


@dataclass
class MusicGenParams:
    style: str
    lyrics: str = ""
    score: str = ""
    cot: str = "full"
    seed: int = 831001
    cfg_scale: float | None = None
    max_seconds: float | None = None
    ode_steps: int | None = None


@dataclass
class MusicOutput:
    audio: Any  # float32 [samples, channels]
    sample_rate: int
    score: str
    timings: dict
    tokens: dict


@dataclass(frozen=True)
class MusicDefaults:
    cot: str
    seed: int
    ode_steps: int
    max_seconds: float
    sample_rate: int
    license_note: str
    cfg_scale: float | None = None


class MusicModelAdapter(ABC):
    name: str
    defaults: MusicDefaults
    cot_choices: tuple[str, ...] = ("full", "melody", "off")
    duration_range: tuple[float, float] = (0, 360)
    fixed_quantize: str | None = None

    def resolve_quantize(self, quantize: str | None) -> str:
        """Return the effective quantization for this adapter."""
        return self.fixed_quantize or quantize or DEFAULT_MUSIC_QUANTIZE

    def describe(self) -> dict:
        """Return model metadata without loading weights."""
        return {
            "adapter": self.name,
            "defaults": asdict(self.defaults),
            "cot_choices": self.cot_choices,
            "duration_range": self.duration_range,
            "fixed_quantize": self.fixed_quantize,
        }

    def validate_params(self, params: MusicGenParams) -> None:
        """Check model-specific limits before weights are loaded."""
        if params.cot not in self.cot_choices:
            raise ValueError(f"{self.name} supports cot: {', '.join(self.cot_choices)}")

    @abstractmethod
    def matches(self, model_dir: Path) -> bool: ...

    @abstractmethod
    def is_component_dir(self, model_dir: Path) -> bool:
        """A companion checkpoint (e.g. a VAE) that is not served on its own."""

    @abstractmethod
    def incomplete_reason(self, model_dir: Path) -> str | None: ...

    @abstractmethod
    def estimate_weight_bytes(self, model_dir: Path, quantize: str) -> int: ...

    @abstractmethod
    def estimate_run_bytes(self, model_dir: Path) -> int:
        """Transient peak of the longest song the context allows."""

    @abstractmethod
    def load(self, model_dir: Path, quantize: str) -> Any: ...

    @abstractmethod
    def generate(
        self, model: Any, params: MusicGenParams, progress: ProgressFn
    ) -> MusicOutput: ...

    @abstractmethod
    def cancel(self, model: Any) -> None: ...
