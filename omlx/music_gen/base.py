# SPDX-License-Identifier: Apache-2.0
"""Music-generation model adapter interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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


class MusicModelAdapter(ABC):
    name: str
    defaults: MusicDefaults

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
