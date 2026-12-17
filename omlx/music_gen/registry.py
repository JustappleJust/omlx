# SPDX-License-Identifier: Apache-2.0
"""Registry of music-generation model adapters."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from .ace import AceMusicAdapter
from .base import MusicModelAdapter
from .yue2.adapter import Yue2Adapter

ADAPTERS: list[MusicModelAdapter] = [Yue2Adapter(), AceMusicAdapter()]


def find_adapter(model_dir: Path | str) -> MusicModelAdapter | None:
    model_dir = Path(model_dir)
    if not model_dir.is_dir():
        return None
    for adapter in ADAPTERS:
        if adapter.matches(model_dir):
            return adapter
    return None


def is_music_model_dir(model_dir: Path | str) -> bool:
    return find_adapter(model_dir) is not None


def is_music_component_dir(model_dir: Path | str) -> bool:
    model_dir = Path(model_dir)
    return model_dir.is_dir() and any(a.is_component_dir(model_dir) for a in ADAPTERS)


def music_available(model_dir: Path | str | None = None) -> bool:
    if model_dir is None:
        return (
            AceMusicAdapter.available()
            or importlib.util.find_spec("tiktoken") is not None
        )
    adapter = find_adapter(model_dir)
    if isinstance(adapter, AceMusicAdapter):
        return adapter.available()
    return (
        isinstance(adapter, Yue2Adapter)
        and importlib.util.find_spec("tiktoken") is not None
    )
