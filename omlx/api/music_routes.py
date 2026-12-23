# SPDX-License-Identifier: Apache-2.0
"""Text-to-music endpoint (``/v1/audio/music``).

Model resolution, loading, memory admission and the eviction-proof lease go
through :func:`omlx.server.get_engine` (``EngineType.MUSIC``), so music models
share the engine pool's LRU / TTL / pinning with every other model type.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import random
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response, StreamingResponse

from ..engine.audio_utils import audio_to_wav_bytes
from ..exceptions import OutOfMemoryError
from ..music_gen.base import (
    MusicGenerationCancelledError,
    MusicGenParams,
    MusicModelAdapter,
    MusicOutput,
)
from ..music_gen.registry import find_adapter, music_available
from ..server_metrics import get_server_metrics
from .music_models import MusicGenerationRequest, MusicGenerationResponse

logger = logging.getLogger(__name__)

router = APIRouter()

_PROGRESS_INTERVAL_S = 0.2


def _resolve_music_entry(model: str):
    from omlx.server import (
        _pool_resolve_model_id,
        _server_state,
        get_claude_tier_aliases,
        get_engine_pool,
    )

    pool = get_engine_pool()
    resolved = _pool_resolve_model_id(
        pool, model, _server_state.settings_manager, get_claude_tier_aliases()
    )
    return pool.get_entry(resolved)


def _params(
    req: MusicGenerationRequest, adapter: MusicModelAdapter | None
) -> MusicGenParams:
    params = MusicGenParams(
        style=req.style,
        lyrics=req.lyrics,
        score=req.score,
        cot=req.cot or (adapter.defaults.cot if adapter else "full"),
        seed=req.seed if req.seed is not None else random.randrange(2**31),
        cfg_scale=req.cfg_scale,
        max_seconds=req.max_seconds,
        ode_steps=req.ode_steps,
    )
    if adapter is not None:
        try:
            adapter.validate_params(params)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
    return params


@asynccontextmanager
async def _acquire(req: MusicGenerationRequest):
    from omlx.server import EngineType, get_engine, get_engine_pool

    entry = _resolve_music_entry(req.model)
    adapter = None
    if entry is not None:
        if entry.engine_type != "audio_music":
            raise HTTPException(
                status_code=400,
                detail=f"Model '{req.model}' is not a music-generation model (type: {entry.model_type}).",
            )
        model_path = Path(entry.model_path)
        adapter = find_adapter(model_path)
        if adapter is None or not music_available(model_path):
            raise HTTPException(
                status_code=503,
                detail=f"Music backend unavailable for model '{req.model}'.",
            )
    params = _params(req, adapter)
    leased: list[str] = []
    engine = await get_engine(
        req.model, EngineType.MUSIC, _lease=True, _leased_out=leased
    )
    try:
        yield engine, (leased[0] if leased else req.model), params
    finally:
        if leased:
            await get_engine_pool().release_engine(leased[0])


def _response(
    model_id: str, params: MusicGenParams, out: MusicOutput
) -> MusicGenerationResponse:
    wav = audio_to_wav_bytes(out.audio, out.sample_rate, channels=out.audio.shape[1])
    return MusicGenerationResponse(
        model=model_id,
        audio=base64.b64encode(wav).decode("ascii"),
        sample_rate=out.sample_rate,
        seconds=round(out.audio.shape[0] / out.sample_rate, 3),
        seed=params.seed,
        score=out.score,
        timings={k: round(v, 2) for k, v in out.timings.items()},
        tokens=out.tokens,
    )


def _record(model_id: str) -> None:
    get_server_metrics().record_request_complete(
        prompt_tokens=0, completion_tokens=0, cached_tokens=0, model_id=model_id
    )


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


async def _generate(
    engine, params: MusicGenParams, request_id: str, raw: Request, on_progress=None
) -> MusicOutput:
    gen = asyncio.ensure_future(
        engine.generate(params, request_id=request_id, on_progress=on_progress)
    )
    try:
        while True:
            done, _ = await asyncio.wait({gen}, timeout=1.0)
            if done:
                return gen.result()
            if await raw.is_disconnected():
                engine.cancel(request_id)
                await asyncio.wait({gen})
                raise HTTPException(status_code=499, detail="Client disconnected")
    except asyncio.CancelledError:
        engine.cancel(request_id)
        raise
    except MusicGenerationCancelledError as e:
        raise HTTPException(status_code=499, detail="Music generation cancelled") from e
    except OutOfMemoryError as e:
        raise HTTPException(status_code=507, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@router.post("/v1/audio/music")
async def create_music(req: MusicGenerationRequest, raw: Request):
    """Generate a song from a style prompt and lyrics.

    ``response_format="wav"`` returns the audio; ``"json"`` returns base64 WAV
    plus the ABC score. ``stream=true`` sends ``progress`` SSE events, then a
    ``result`` event carrying the JSON response.
    """
    from ..server import _gateway_target, _server_state

    target = _gateway_target(req.model, "audio_music")
    if target is not None:
        return await _server_state.gateway.forward_json(target, "music", await raw.json())
    request_id = f"music-{uuid.uuid4().hex[:12]}"
    if not req.stream:
        async with _acquire(req) as (engine, model_id, params):
            out = await _generate(engine, params, request_id, raw)
        _record(model_id)
        if req.response_format == "json":
            return _response(model_id, params, out)
        wav = audio_to_wav_bytes(
            out.audio, out.sample_rate, channels=out.audio.shape[1]
        )
        return Response(
            content=wav,
            media_type="audio/wav",
            headers={"X-Music-Seed": str(params.seed)},
        )

    queue: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_running_loop()
    last = {"stage": None, "at": 0.0}

    def on_progress(stage: str, done: int, total: int) -> None:
        now = time.monotonic()
        if (
            stage == last["stage"]
            and done != total
            and now - last["at"] < _PROGRESS_INTERVAL_S
        ):
            return
        last.update(stage=stage, at=now)
        loop.call_soon_threadsafe(
            queue.put_nowait,
            ("progress", {"stage": stage, "done": done, "total": total}),
        )

    async def run() -> None:
        try:
            async with _acquire(req) as (engine, model_id, params):
                await queue.put(
                    ("progress", {"stage": "loaded", "done": 0, "total": 0})
                )
                out = await _generate(engine, params, request_id, raw, on_progress)
            _record(model_id)
            await queue.put(("result", _response(model_id, params, out).model_dump()))
        except HTTPException as e:
            await queue.put(
                ("error", {"status": e.status_code, "detail": str(e.detail)})
            )
        except Exception as e:
            logger.exception("Music generation failed")
            await queue.put(("error", {"status": 500, "detail": str(e)}))

    async def events():
        task = asyncio.ensure_future(run())
        try:
            while True:
                event, data = await queue.get()
                yield _sse(event, data)
                if event in ("result", "error"):
                    return
        finally:
            if not task.done():
                task.cancel()

    return StreamingResponse(events(), media_type="text/event-stream")


@router.post("/v1/audio/music/cancel")
async def cancel_music(raw: Request):
    """Cancel every running song on the named model (``{"model": ...}``)."""
    body = await raw.json()
    entry = _resolve_music_entry(body.get("model", ""))
    if entry is None or entry.engine is None or entry.engine_type != "audio_music":
        return {"cancelled": False}
    return {"cancelled": entry.engine.cancel_all()}
