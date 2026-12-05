# SPDX-License-Identifier: Apache-2.0
"""YuE2 (m-a-p) text-to-music adapter."""

from __future__ import annotations

import json
from pathlib import Path

from ..base import (
    MusicDefaults,
    MusicGenerationCancelledError,
    MusicGenParams,
    MusicModelAdapter,
    MusicOutput,
    ProgressFn,
)
from . import protocol as proto
from .model import Yue2Model
from .pipeline import GenerationCancelledError, MusicParams, Yue2Pipeline
from .vae import YuE2Vae

_KV_BYTES_PER_TOKEN = (
    28 * 2 * 8 * 128 * 2
)  # layers * (K, V) * kv_heads * head_dim * bf16


def _model_type(model_dir: Path) -> str | None:
    try:
        config = json.loads((model_dir / "config.json").read_text())
    except (OSError, ValueError):
        return None
    return config.get("model_type") if isinstance(config, dict) else None


def find_vae_dir(model_dir: Path) -> Path | None:
    """The YuE2 VAE beside the backbone.

    Looks in ``vae/``, the sibling folders, the folders of sibling orgs
    (``root/org/model``) and, for a Hugging Face cache snapshot, the other
    repos' snapshots.
    """
    candidates = [model_dir / "vae"]
    if model_dir.parent.name == "snapshots":
        candidates += sorted(model_dir.parents[2].glob("models--*/snapshots/*"))
    else:
        candidates += sorted(p for p in model_dir.parent.iterdir() if p != model_dir)
        candidates += sorted(
            p
            for org in model_dir.parent.parent.iterdir()
            if org.is_dir() and org != model_dir.parent
            for p in org.iterdir()
        )
    for c in candidates:
        if (
            c.is_dir()
            and _model_type(c) == "yue2_vae"
            and (c / "decoder.safetensors").exists()
        ):
            return c
    return None


class Yue2Adapter(MusicModelAdapter):
    name = "yue2"
    defaults = MusicDefaults(
        cot="full",
        seed=831001,
        ode_steps=32,
        max_seconds=0.0,
        sample_rate=48000,
        license_note="YuE2 weights are CC BY-NC 4.0 (non-commercial).",
    )

    def matches(self, model_dir: Path) -> bool:
        return _model_type(model_dir) == "yue2"

    def is_component_dir(self, model_dir: Path) -> bool:
        return _model_type(model_dir) == "yue2_vae"

    def incomplete_reason(self, model_dir: Path) -> str | None:
        if not any(model_dir.glob("model*.safetensors")):
            return "no model*.safetensors"
        if not (model_dir / "qwen.tiktoken").exists():
            return "no qwen.tiktoken"
        if find_vae_dir(model_dir) is None:
            return "no YuE2 VAE (e.g. mlx-community/YuE2-Vae-fp32) beside it"
        return None

    def estimate_weight_bytes(self, model_dir: Path, quantize: str) -> int:
        vae = find_vae_dir(model_dir)
        return Yue2Model.weight_bytes(model_dir, quantize) + (
            YuE2Vae.weight_bytes(vae) if vae else 0
        )

    def estimate_run_bytes(self, model_dir: Path) -> int:
        # The larger of one VAE tile (~5.5 GB at 1024 core frames, measured on
        # M5 Max) and a full-context NAR chunk (AR prefill cache + its K/V).
        return max(6 << 30, 2 * _KV_BYTES_PER_TOKEN * proto.CONTEXT + (1 << 30))

    def load(self, model_dir: Path, quantize: str) -> Yue2Pipeline:
        vae = find_vae_dir(model_dir)
        if vae is None:
            raise ValueError(self.incomplete_reason(model_dir))
        return Yue2Pipeline(
            model_dir, vae, quantize=None if quantize == "bf16" else quantize
        )

    def generate(
        self, model: Yue2Pipeline, params: MusicGenParams, progress: ProgressFn
    ) -> MusicOutput:
        p = MusicParams(
            style=params.style,
            lyrics=params.lyrics,
            score=params.score,
            cot=params.cot,
            seed=params.seed,
            cfg_scale=-1.0 if params.cfg_scale is None else params.cfg_scale,
            max_seconds=params.max_seconds or 0.0,
            ode_steps=params.ode_steps or model.default_ode_steps,
        )
        try:
            r = model.generate(p, progress)
        except GenerationCancelledError as e:
            raise MusicGenerationCancelledError() from e
        return MusicOutput(
            audio=r.audio,
            sample_rate=r.sample_rate,
            score=r.score,
            timings=r.timings,
            tokens=r.tokens,
        )

    def cancel(self, model: Yue2Pipeline) -> None:
        model.cancel()
