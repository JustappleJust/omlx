# SPDX-License-Identifier: Apache-2.0
"""Native MLX adapter for the packed ACE Music V1 Flash checkpoint."""

from __future__ import annotations

import json
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event

import mlx.core as mx
import mlx.nn as nn
import numpy as np

try:
    from mlx_audio.music.models import ace_music
    from mlx_audio.music.models.ace_music.config import GenerationRequest
except ImportError:
    ace_music = None

from .base import (
    MusicDefaults,
    MusicGenerationCancelledError,
    MusicGenParams,
    MusicModelAdapter,
    MusicOutput,
    ProgressFn,
)

_MODEL_TYPE = "ace-music-v1-flash"
_WEIGHT_FILES = (
    "lm/model.safetensors",
    "lm/loop/weights.safetensors",
    "dit/weights.safetensors",
    "decoder/weights.safetensors",
)
_OPTIONAL_LOOP_WEIGHTS = "lm/loop/initial_state.safetensors"
_REQUIRED_FILES = _WEIGHT_FILES + (
    "lm/config.json",
    "lm/loop/config.json",
    "lm/tokenizer.json",
    "lm/tokenizer_config.json",
    "dit/config.json",
    "dit/tokenizer/tokenizer.json",
    "dit/tokenizer/tokenizer_config.json",
    "decoder/config.json",
)
_PROGRESS_STAGES = {
    "plan": "score",
    "abc": "score",
    "music": "song",
    "denoise": "latents",
    "decode": "decode",
}


def _load_packed_lm(
    model: nn.Module, weights: dict[str, mx.array], config: dict
) -> None:
    quantization = config.get("quantization")
    if quantization != {"bits": 8, "group_size": 64, "mode": "affine"}:
        raise ValueError("ACE Music requires an 8-bit affine LM with group size 64")

    def packed(path: str, module: nn.Module) -> bool:
        if f"{path}.scales" not in weights:
            return False
        if weights[f"{path}.weight"].dtype != mx.uint32:
            raise ValueError(f"Invalid packed weight dtype for {path}")
        return True

    nn.quantize(model, **quantization, class_predicate=packed)
    model.load_weights(list(weights.items()), strict=True)


@dataclass
class _AceRuntime:
    backend: ace_music.Model
    cancelled: Event = field(default_factory=Event)


class AceMusicAdapter(MusicModelAdapter):
    """ACE Music V1 Flash with fixed 8-bit LM weights and native audio decoding."""

    name = "ace_music"
    fixed_quantize = "int8"
    cot_choices = ("melody", "full")
    duration_range = (1.0, 360.0)
    defaults = MusicDefaults(
        cot="melody",
        seed=0,
        ode_steps=15,
        max_seconds=30.0,
        sample_rate=48000,
        license_note="ACE Music V1 Flash weights use the ACE Music V1 Flash Community License.",
        cfg_scale=1.0,
    )

    @staticmethod
    def available() -> bool:
        return ace_music is not None

    def matches(self, model_dir: Path) -> bool:
        try:
            config = json.loads((model_dir / "config.json").read_text())
        except (OSError, ValueError):
            return False
        return isinstance(config, dict) and config.get("model") == _MODEL_TYPE

    def is_component_dir(self, model_dir: Path) -> bool:
        if model_dir.name in {"lm", "drafter", "dit", "decoder"}:
            return self.matches(model_dir.parent)
        if (model_dir.parent.name, model_dir.name) in {
            ("lm", "loop"),
            ("dit", "tokenizer"),
        }:
            return self.matches(model_dir.parent.parent)
        return False

    def incomplete_reason(self, model_dir: Path) -> str | None:
        missing = [name for name in _REQUIRED_FILES if not (model_dir / name).is_file()]
        return f"missing ACE Music files: {', '.join(missing)}" if missing else None

    def estimate_weight_bytes(self, model_dir: Path, quantize: str) -> int:
        paths = [model_dir / name for name in (*_WEIGHT_FILES, _OPTIONAL_LOOP_WEIGHTS)]
        return sum(path.stat().st_size for path in paths if path.is_file())

    def estimate_run_bytes(self, model_dir: Path) -> int:
        # Streaming DiT and decoder use fixed windows; only LM cache grows with duration.
        return 4 << 30

    def load(self, model_dir: Path, quantize: str) -> _AceRuntime:
        if ace_music is None:
            raise RuntimeError(
                "Installed mlx-audio does not provide the ACE Music backend"
            )
        if missing := self.incomplete_reason(model_dir):
            raise FileNotFoundError(missing)
        config = json.loads((model_dir / "lm/config.json").read_text())
        model = ace_music.Model(ace_music.ModelConfig(model_path=str(model_dir)))
        weights = model.sanitize(ace_music.load_runtime_weights(model_dir))
        _load_packed_lm(model, weights, config)
        # The hook's quantize pass ignores already quantized Linear and Embedding leaves.
        return _AceRuntime(model.post_load_hook(model, model_dir))

    def _request(self, params: MusicGenParams) -> GenerationRequest:
        if not self.available():
            raise RuntimeError(
                "Installed mlx-audio does not provide the ACE Music backend"
            )
        super().validate_params(params)
        return GenerationRequest(
            prompt=params.style,
            lyrics=params.lyrics,
            score=params.score or None,
            generate_score=params.cot == "full",
            duration=self.defaults.max_seconds
            if params.max_seconds is None
            else params.max_seconds,
            steps=self.defaults.ode_steps
            if params.ode_steps is None
            else params.ode_steps,
            guidance=self.defaults.cfg_scale
            if params.cfg_scale is None
            else params.cfg_scale,
            seed=params.seed,
        )

    def validate_params(self, params: MusicGenParams) -> None:
        self._request(params)

    def generate(
        self, model: _AceRuntime, params: MusicGenParams, progress: ProgressFn
    ) -> MusicOutput:
        def check_cancelled() -> None:
            if model.cancelled.is_set():
                raise MusicGenerationCancelledError()

        def report(stage: str, done: int, total: int) -> None:
            check_cancelled()
            progress(_PROGRESS_STAGES[stage], done, total)
            check_cancelled()

        chunks = []
        try:
            check_cancelled()
            request = self._request(params)
            with closing(
                model.backend.generate(
                    request.prompt,
                    lyrics=request.lyrics,
                    score=request.score,
                    generate_score=request.generate_score,
                    duration=request.duration,
                    steps=request.steps,
                    cfg_scale=request.guidance,
                    seed=request.seed,
                    progress_callback=report,
                )
            ) as iterator:
                for chunk in iterator:
                    check_cancelled()
                    chunks.append(np.asarray(chunk.audio, dtype=np.float32))
            check_cancelled()
        finally:
            model.cancelled.clear()
        if not chunks:
            raise RuntimeError("ACE Music generated no audio")
        metadata = chunk.prompt
        return MusicOutput(
            audio=np.concatenate(chunks, axis=0),
            sample_rate=chunk.sample_rate,
            score=metadata["score"] or "",
            timings={"total_s": chunk.processing_time_seconds},
            tokens={"song": len(metadata["music_tokens"])},
        )

    def cancel(self, model: _AceRuntime) -> None:
        model.cancelled.set()
