# SPDX-License-Identifier: Apache-2.0
"""Serve foreground extraction through a precompiled macOS Vision helper."""

from __future__ import annotations

import asyncio
import logging
import os
import platform
import sys
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import TYPE_CHECKING, TypeVar

from ..exceptions import SchedulerQueueFullError

if TYPE_CHECKING:
    from PIL.Image import Image

    from ..settings import GlobalSettings

MODEL_ID = "macos-vision"
MAX_OUTPUT_BYTES = 128 * 1024 * 1024
_TIMEOUT_SECONDS = 120
_OUTPUT_TOO_LARGE_EXIT = 2
_INFERENCE_LOCK = Lock()
_T = TypeVar("_T")
logger = logging.getLogger(__name__)


class OutputTooLargeError(Exception):
    """The combined PNGs exceed the response byte budget."""


def enabled(settings: GlobalSettings | None) -> bool:
    """Whether the operator opted in to the built-in model."""
    return settings is not None and settings.integrations.macos_vision_enabled


def executable() -> Path | None:
    """Find the packaged helper or the editable checkout's build output."""
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return None
    major = platform.mac_ver()[0].partition(".")[0]
    if not major.isdecimal() or int(major) < 15:
        return None
    package = Path(__file__).resolve().parents[1]
    bundled = package / "native" / "bin" / MODEL_ID
    if bundled.is_file() and os.access(bundled, os.X_OK):
        return bundled
    root = package.parent
    if (root / "scripts" / "build_macos_vision.sh").is_file():
        built = root / "build" / MODEL_ID / MODEL_ID
        if built.is_file() and os.access(built, os.X_OK):
            return built
    return None


async def _file_io(operation: Callable[[], _T]) -> _T:
    # Keep the temporary directory alive until an in-flight file operation ends.
    task = asyncio.create_task(asyncio.to_thread(operation))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        await asyncio.gather(task, return_exceptions=True)
        raise


async def remove_background(helper: Path, image: Image, n: int | None) -> list[bytes]:
    """Return the individual foreground PNGs in Vision instance order."""
    if not _INFERENCE_LOCK.acquire(blocking=False):
        raise SchedulerQueueFullError(1, 1)
    try:
        with TemporaryDirectory(prefix="omlx-vision-") as temp:
            directory = Path(temp)
            source = directory / "input.png"
            await _file_io(lambda: image.save(source, format="PNG", exif=b""))
            limit = min(n, sys.maxsize) if n is not None else sys.maxsize
            process = await asyncio.create_subprocess_exec(
                helper,
                source,
                directory,
                str(limit),
                str(MAX_OUTPUT_BYTES),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                stdout, stderr = await asyncio.wait_for(
                    process.communicate(), timeout=_TIMEOUT_SECONDS
                )
            except (TimeoutError, asyncio.CancelledError):
                with suppress(ProcessLookupError):
                    process.kill()
                await process.communicate()
                raise
            if process.returncode == _OUTPUT_TOO_LARGE_EXIT:
                raise OutputTooLargeError
            if process.returncode != 0:
                logger.error(
                    "%s helper exited with %s: %s",
                    MODEL_ID,
                    process.returncode,
                    stderr.decode(errors="replace").strip(),
                )
                raise RuntimeError("macOS Vision helper failed.")
            try:
                count = int(stdout)
            except ValueError as exc:
                raise RuntimeError(
                    "macOS Vision helper did not report a result count."
                ) from exc
            if not 0 <= count <= limit:
                raise RuntimeError(
                    "macOS Vision helper reported an invalid result count."
                )
            return await _file_io(
                lambda: [(directory / f"{i}.png").read_bytes() for i in range(count)]
            )
    finally:
        _INFERENCE_LOCK.release()
