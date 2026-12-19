# SPDX-License-Identifier: Apache-2.0
"""Run the built-in Apple Speech Framework transcription helper."""

from __future__ import annotations

import asyncio
import json
import os
import platform
import shutil
import sys
from collections.abc import AsyncIterator
from contextlib import aclosing, suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import TYPE_CHECKING, Annotated, Literal

import anyio
from pydantic import BaseModel, Field, TypeAdapter

from ..exceptions import SchedulerQueueFullError

if TYPE_CHECKING:
    from ..settings import GlobalSettings

MODEL_ID = "macos-transcribe"
_TIMEOUT_SECONDS = 600
_MAX_PCM_BYTES = 512 * 1024 * 1024
_INFERENCE_LOCK = Lock()
_DEMUXERS = {
    ".aac": "aac",
    ".flac": "flac",
    ".m4a": "mov",
    ".m4v": "mov",
    ".mkv": "matroska,webm",
    ".mov": "mov",
    ".mp3": "mp3",
    ".mp4": "mov",
    ".mpeg": "mpeg,mp3",
    ".mpga": "mp3",
    ".ogg": "ogg",
    ".opus": "ogg",
    ".wav": "wav",
    ".webm": "matroska,webm",
}


class TranscriptionError(Exception):
    """A native transcription failure with a client-safe message."""

    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code


class _InvalidAudio(TranscriptionError):
    def __init__(self):
        super().__init__(400, "The uploaded file could not be decoded as audio.")


class Ready(BaseModel):
    type: Literal["ready"]
    language: str
    duration: float


class Word(BaseModel):
    word: str
    start: float
    end: float


class Segment(BaseModel):
    text: str
    start: float
    end: float
    words: list[Word] | None = None


class _SegmentEvent(BaseModel):
    type: Literal["segment"]
    segment: Segment


class _Done(BaseModel):
    type: Literal["done"]


_EVENT = TypeAdapter(Annotated[Ready | _SegmentEvent | _Done, Field(discriminator="type")])


def enabled(settings: GlobalSettings | None) -> bool:
    """Whether the operator opted in to the native model."""
    return settings is not None and settings.integrations.macos_transcribe_enabled


def executable() -> Path | None:
    """Find the packaged helper or the editable checkout's build output."""
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return None
    major = platform.mac_ver()[0].partition(".")[0]
    if not major.isdecimal() or int(major) < 26:
        return None
    package = Path(__file__).resolve().parents[1]
    bundled = package / "native" / "bin" / MODEL_ID
    if bundled.is_file() and os.access(bundled, os.X_OK):
        return bundled
    root = package.parent
    if (root / "scripts" / "build_macos_transcribe.sh").is_file():
        built = root / "build" / MODEL_ID / MODEL_ID
        if built.is_file() and os.access(built, os.X_OK):
            return built
    return None


async def _reap(process: asyncio.subprocess.Process) -> None:
    if process.returncode is None:
        with suppress(ProcessLookupError):
            process.kill()
        with anyio.CancelScope(shield=True):
            await process.communicate()


async def _helper_events(
    helper: Path, source: Path, request: bytes, deadline: float,
) -> AsyncIterator[Ready | Segment]:
    process = await asyncio.create_subprocess_exec(
        helper, source,
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL, limit=1024 * 1024,
    )
    assert process.stdin is not None and process.stdout is not None
    try:
        process.stdin.write(request)
        async with asyncio.timeout_at(deadline):
            await process.stdin.drain()
        process.stdin.close()
        ready = False
        done = False
        while True:
            async with asyncio.timeout_at(deadline):
                line = await process.stdout.readline()
            if not line:
                break
            event = _EVENT.validate_json(line)
            if isinstance(event, Ready) and not ready:
                ready = True
                yield event
            elif isinstance(event, _SegmentEvent) and ready and not done:
                yield event.segment
            elif isinstance(event, _Done) and ready and not done:
                done = True
            else:
                raise TranscriptionError(502, "The macOS Speech helper sent an invalid event sequence.")
        async with asyncio.timeout_at(deadline):
            status = await process.wait()
        if status == 0 and done:
            return
        if status == 65 and not ready:
            raise _InvalidAudio()
        if status == 66:
            raise TranscriptionError(400, "Apple Speech does not support the requested locale or vocabulary hints for this locale.")
        if status == 69:
            raise TranscriptionError(503, "The Apple Speech language assets could not be installed or opened on this Mac.")
        raise TranscriptionError(502, "Apple Speech failed to complete the transcription.")
    except (ValueError, BrokenPipeError, ConnectionResetError) as exc:
        raise TranscriptionError(502, "The macOS Speech helper returned an invalid response.") from exc
    finally:
        await _reap(process)


async def _decode(source: Path, output: Path, deadline: float) -> None:
    demuxers = _DEMUXERS.get(source.suffix)
    if demuxers is None:
        raise _InvalidAudio()
    decoder = shutil.which("ffmpeg")
    if decoder is None:
        raise TranscriptionError(400, "macOS could not decode this audio file; try WAV or install ffmpeg for additional formats.")
    process = await asyncio.create_subprocess_exec(
        decoder, "-nostdin", "-protocol_whitelist", "file", "-format_whitelist", demuxers,
        "-i", source, "-map", "0:a:0", "-ac", "1", "-ar", "16000",
        "-c:a", "pcm_s16le", "-fs", str(_MAX_PCM_BYTES), output,
        stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        async with asyncio.timeout_at(deadline):
            status = await process.wait()
    finally:
        await _reap(process)
    if status != 0:
        raise _InvalidAudio()
    if output.stat().st_size >= _MAX_PCM_BYTES:
        raise TranscriptionError(413, "The decoded audio exceeds the macOS transcription size limit.")


async def transcribe(
    helper: Path, audio: bytes, filename: str, *,
    language: str | None, keywords: list[str], words: bool,
) -> AsyncIterator[Ready | Segment]:
    """Yield the audio metadata and finalized segments from one native job."""
    if not _INFERENCE_LOCK.acquire(blocking=False):
        raise SchedulerQueueFullError(1, 1)
    try:
        with TemporaryDirectory(prefix="omlx-transcribe-") as temp:
            directory = Path(temp)
            suffix = Path(filename).suffix.lower()
            source = directory / ("input" + (suffix if suffix in _DEMUXERS else ".wav"))
            await anyio.to_thread.run_sync(source.write_bytes, audio)
            del audio
            request = json.dumps({"language": language, "keywords": keywords, "words": words}).encode()
            deadline = asyncio.get_running_loop().time() + _TIMEOUT_SECONDS
            try:
                async with aclosing(_helper_events(helper, source, request, deadline)) as events:
                    async for event in events:
                        yield event
                return
            except _InvalidAudio:
                decoded = directory / "decoded.wav"
                await _decode(source, decoded, deadline)
                async with aclosing(_helper_events(helper, decoded, request, deadline)) as events:
                    async for event in events:
                        yield event
    except TimeoutError as exc:
        raise TranscriptionError(504, "macOS transcription timed out.") from exc
    except OSError as exc:
        raise TranscriptionError(503, "The macOS transcription helper or audio decoder could not run.") from exc
    finally:
        _INFERENCE_LOCK.release()
