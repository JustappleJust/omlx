# SPDX-License-Identifier: Apache-2.0
"""Text-to-music engine.

Model-specific work is delegated to a
:class:`~omlx.music_gen.base.MusicModelAdapter`. Load, generate and unload
run on the single MLX executor, and the engine pool sizes and evicts the
model like any other (LRU, TTL, pin). One song runs at a time.
"""

from __future__ import annotations

import asyncio
import gc
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import mlx.core as mx

from ..engine_core import get_mlx_executor
from ..exceptions import OutOfMemoryError, is_metal_out_of_memory
from ..music_gen import DEFAULT_MUSIC_QUANTIZE
from ..music_gen.base import (
    QUANTIZE_CHOICES,
    MusicGenerationCancelledError,
    MusicGenParams,
    MusicModelAdapter,
    MusicOutput,
)
from ..music_gen.registry import find_adapter
from .base import BaseNonStreamingEngine

logger = logging.getLogger(__name__)


class MusicGenEngine(BaseNonStreamingEngine):
    """Engine serving one text-to-music model."""

    def __init__(self, model_name: str, quantize: str = DEFAULT_MUSIC_QUANTIZE):
        super().__init__()
        if quantize not in QUANTIZE_CHOICES:
            raise ValueError(
                f"Unsupported music quantization {quantize!r}; expected one of {QUANTIZE_CHOICES}"
            )
        self._model_name = model_name
        self._quantize = quantize
        self._adapter: MusicModelAdapter | None = None
        self._model: Any = None
        self._lock = asyncio.Lock()
        self._running_request: str | None = None
        self._songs_generated = 0
        self._seconds_generated = 0.0
        self._load_seconds: float | None = None

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def quantize(self) -> str:
        return self._quantize

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def get_stats(self) -> dict[str, Any]:
        return {
            "model_name": self._model_name,
            "engine_type": "audio_music",
            "adapter": self._adapter.name if self._adapter else None,
            "quantize": self._quantize,
            "loaded": self._model is not None,
            "load_seconds": self._load_seconds,
            "songs_generated": self._songs_generated,
            "seconds_generated": round(self._seconds_generated, 1),
            "busy": self._running_request is not None,
        }

    def defaults(self) -> dict[str, Any]:
        if self._adapter is None:
            return {}
        d = self._adapter.defaults
        return {
            "cot": d.cot,
            "seed": d.seed,
            "ode_steps": d.ode_steps,
            "max_seconds": d.max_seconds,
            "sample_rate": d.sample_rate,
            "license_note": d.license_note,
        }

    async def start(self) -> None:
        if self._model is not None:
            return
        path = Path(self._model_name)
        self._adapter = find_adapter(path)
        if self._adapter is None:
            raise ValueError(f"No music-generation adapter matches {self._model_name}")
        adapter, quantize = self._adapter, self._quantize
        logger.info(
            "Starting music engine: %s (adapter=%s, quantize=%s)",
            self._model_name,
            adapter.name,
            quantize,
        )

        def _load_sync():
            t0 = time.monotonic()
            model = adapter.load(path, quantize)
            mx.synchronize()
            mx.clear_cache()
            return model, time.monotonic() - t0

        loop = asyncio.get_running_loop()
        self._model, self._load_seconds = await loop.run_in_executor(
            get_mlx_executor(), _load_sync
        )
        logger.info(
            "Music engine started: %s in %.1fs", self._model_name, self._load_seconds
        )

    async def stop(self) -> None:
        if self._model is None:
            return
        if self._running_request is not None:
            self._adapter.cancel(self._model)
        async with self._lock:
            logger.info("Stopping music engine: %s", self._model_name)
            self._model = None
            gc.collect()
            await asyncio.get_running_loop().run_in_executor(
                get_mlx_executor(), lambda: (mx.synchronize(), mx.clear_cache())
            )
        logger.info("Music engine stopped: %s", self._model_name)

    async def generate(
        self,
        params: MusicGenParams,
        request_id: str | None = None,
        on_progress: Callable[[str, int, int], None] | None = None,
    ) -> MusicOutput:
        """Generate one song. Raises MusicGenerationCancelledError on cancel.

        ``on_progress(stage, done, total)`` is called from the MLX thread.
        """
        if self._model is None or self._adapter is None:
            raise RuntimeError("Music engine not started")
        activity_id = self._begin_activity(
            "music",
            detail=None,
            total_items=0,
            metadata={"stage": "queued", "completed_items": 0},
        )
        key = request_id or activity_id
        loop = asyncio.get_running_loop()
        adapter, model = self._adapter, self._model

        def progress(stage: str, done: int, total: int) -> None:
            self._update_activity(
                activity_id, total_items=total, stage=stage, completed_items=done
            )
            if on_progress is not None:
                on_progress(stage, done, total)

        def _run() -> MusicOutput:
            return adapter.generate(model, params, progress)

        try:
            async with self._lock:
                self._running_request = key
                try:
                    out = await loop.run_in_executor(get_mlx_executor(), _run)
                except MusicGenerationCancelledError:
                    raise
                except Exception as e:
                    if is_metal_out_of_memory(e):
                        raise OutOfMemoryError(str(e)) from e
                    raise
                finally:
                    self._running_request = None
        except asyncio.CancelledError:
            adapter.cancel(model)
            raise
        finally:
            await self._finish_activity(activity_id)
        self._songs_generated += 1
        self._seconds_generated += out.audio.shape[0] / out.sample_rate
        return out

    def cancel(self, request_id: str) -> bool:
        if self._running_request != request_id:
            return False
        self._adapter.cancel(self._model)
        return True

    def cancel_all(self) -> bool:
        if self._running_request is None:
            return False
        self._adapter.cancel(self._model)
        return True
