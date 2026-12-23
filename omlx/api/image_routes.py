# SPDX-License-Identifier: Apache-2.0
"""OpenAI-compatible image generation, editing, and built-in foreground extraction."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Optional, TypeVar

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from starlette.datastructures import UploadFile

from ..exceptions import OutOfMemoryError, SchedulerQueueFullError
from ..image_gen.registry import find_adapter, mflux_available
from ..server_metrics import get_server_metrics
from ..utils import macos_vision
from .image_io import MAX_EDIT_IMAGES, decode_base64_image, decode_image, read_upload
from .image_models import (
    ImageData,
    ImageEditRequest,
    ImageGenerationRequest,
    ImageGenerationResponse,
    ImageUsage,
    VisionEditRequest,
    parse_size,
)

logger = logging.getLogger(__name__)

router = APIRouter()
generation_router = APIRouter()


@asynccontextmanager
async def _acquire(model: str, needs_edit: bool = False):
    """Yield ``(engine, pool_model_id)`` under an eviction-proof lease.

    A diffusion run holds the GPU for seconds to minutes; the lease keeps the
    memory enforcer's LRU from evicting the model mid-generation.
    """
    from omlx.server import (
        EngineType,
        _pool_resolve_model_id,
        _server_state,
        get_claude_tier_aliases,
        get_engine,
        get_engine_pool,
    )

    # Reject a known non-image model before get_engine loads it (and
    # possibly evicts other models) only to fail the type check.
    pool = get_engine_pool()
    try:
        resolved = _pool_resolve_model_id(
            pool, model, _server_state.settings_manager, get_claude_tier_aliases()
        )
        entry = pool.get_entry(resolved)
    except Exception:
        entry = None
    if entry is not None and entry.engine_type != "image":
        raise HTTPException(
            status_code=400,
            detail=f"Model '{model}' is not an image-generation model "
            f"(type: {entry.model_type}).",
        )
    if needs_edit and entry is not None:
        adapter = find_adapter(entry.model_path)
        if adapter is not None and not adapter.capabilities.edit:
            raise HTTPException(
                status_code=400,
                detail=f"Model '{model}' does not support image editing.",
            )

    leased: list = []
    engine = await get_engine(model, EngineType.IMAGE, _lease=True, _leased_out=leased)
    try:
        yield engine, (leased[0] if leased else model)
    finally:
        if leased:
            await get_engine_pool().release_engine(leased[0])


def _server_state():
    from omlx.server import _server_state

    return _server_state


def _model_defaults(model_id: str) -> dict:
    """Per-model defaults saved in the admin model settings."""
    try:
        sm = getattr(_server_state(), "settings_manager", None)
        if sm is None:
            return {}
        s = sm.get_settings(model_id)
        out = {}
        if s.image_default_steps:
            out["steps"] = s.image_default_steps
        if s.image_default_guidance is not None:
            out["guidance"] = s.image_default_guidance
        if s.image_default_size:
            out["width"], out["height"] = parse_size(s.image_default_size)
        return out
    except Exception:  # pragma: no cover - settings are best effort
        logger.debug("Could not read image model defaults", exc_info=True)
        return {}


def _check_not_quantizing() -> None:
    oq_manager = getattr(_server_state(), "oq_manager", None)
    if oq_manager and oq_manager.is_quantizing:
        raise HTTPException(
            status_code=503,
            detail="Server is busy with oQ quantization. Please try again after quantization completes.",
        )


def _encode_image(
    png_or_raster: bytes,
    output_format: str,
    response_format: str,
    seed: int | None = None,
) -> ImageData:
    b64 = base64.b64encode(png_or_raster).decode("ascii")
    if response_format == "url":
        return ImageData(url=f"data:image/{output_format};base64,{b64}", seed=seed)
    return ImageData(b64_json=b64, seed=seed)


async def _run(
    request: ImageGenerationRequest,
    raw: Request,
    references: Optional[list] = None,
    mask=None,
    strength: Optional[float] = None,
) -> ImageGenerationResponse:
    """Shared generate/edit flow: lease, build params, run, encode response."""
    _check_not_quantizing()
    request_id = f"img-{uuid.uuid4().hex[:12]}"
    async with _acquire(request.model, needs_edit=bool(references)) as (engine, model_id):
        defaults = _model_defaults(model_id)
        width = height = None
        if request.size:
            width, height = parse_size(request.size)
        elif not references:
            width, height = defaults.get("width"), defaults.get("height")
        steps = request.effective_steps or defaults.get("steps")
        guidance = request.effective_guidance
        if guidance is None:
            guidance = defaults.get("guidance")
        try:
            params = engine.build_params(
                prompt=request.prompt,
                width=width,
                height=height,
                steps=steps,
                guidance=guidance,
                seed=request.seed,
                negative_prompt=request.negative_prompt,
                references=references,
                mask=mask,
                strength=strength,
                accel=request.accel,
                scheduler=request.scheduler,
            )
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

        gen = asyncio.ensure_future(
            engine.generate(
                params,
                n=request.n,
                output_format=request.output_format,
                request_id=request_id,
            )
        )
        # Abort the diffusion loop if the client goes away.
        try:
            while True:
                done, _ = await asyncio.wait({gen}, timeout=1.0)
                if done:
                    break
                if await raw.is_disconnected():
                    engine.cancel(request_id)
                    try:
                        await gen
                    except Exception:
                        pass
                    raise HTTPException(status_code=499, detail="Client disconnected")
            results = gen.result()
        except asyncio.CancelledError:
            engine.cancel(request_id)
            raise
        except OutOfMemoryError as e:
            raise HTTPException(status_code=507, detail=str(e)) from e
        except SchedulerQueueFullError:
            raise
        except ValueError as e:
            logger.exception("Image generation failed (model=%s)", model_id)
            raise HTTPException(status_code=400, detail=str(e)) from e
        except HTTPException:
            raise
        except Exception as e:
            logger.exception("Image generation failed")
            raise HTTPException(status_code=500, detail=f"Image generation failed: {e}") from e

    data = [
        _encode_image(
            r["data"], request.output_format, request.response_format, r["seed"]
        )
        for r in results
    ]

    try:
        get_server_metrics().record_request_complete(
            prompt_tokens=0,
            completion_tokens=0,
            cached_tokens=0,
            model_id=model_id,
        )
    except Exception:  # pragma: no cover
        pass

    return ImageGenerationResponse(
        created=int(time.time()),
        data=data,
        output_format=request.output_format,
        size=f"{params.width}x{params.height}",
        usage=ImageUsage(
            steps=params.steps,
            width=params.width,
            height=params.height,
            seconds=round(sum(r["seconds"] for r in results), 3),
            references=len(params.references),
        ),
    )


@generation_router.post(
    "/v1/images/generations", response_model=ImageGenerationResponse
)
async def create_image(request: ImageGenerationRequest, raw: Request):
    from ..server import _gateway_target, _server_state

    target = _gateway_target(request.model, "image")
    if target is not None:
        return await _server_state.gateway.forward_json(
            target, "images_generations", await raw.json()
        )
    if request.model == macos_vision.MODEL_ID:
        raise HTTPException(
            status_code=400, detail="macos-vision only supports image edits."
        )
    return await _run(request, raw)


_FORM_LIST_FIELDS = ("image", "image[]", "images", "images[]")
_EditRequest = TypeVar("_EditRequest", ImageEditRequest, VisionEditRequest)


def _validate_edit(schema: type[_EditRequest], payload: object) -> _EditRequest:
    try:
        return schema.model_validate(payload)
    except ValidationError as e:
        errors = e.errors(include_url=False, include_context=False, include_input=False)
        raise HTTPException(status_code=422, detail=errors) from e


def _vision_response(pngs: list[bytes], response_format: str) -> JSONResponse:
    result = ImageGenerationResponse(
        created=int(time.time()),
        data=[_encode_image(png, "png", response_format) for png in pngs],
        output_format="png",
    )
    return JSONResponse(result.model_dump(exclude_none=True))


async def _edit_vision(
    raw: Request,
    payload: dict[str, object],
    uploads: list[UploadFile] | None,
    mask_upload: UploadFile | str | None,
) -> JSONResponse:
    if not macos_vision.enabled(_server_state().global_settings):
        raise HTTPException(
            status_code=404, detail="The macos-vision model is disabled."
        )
    helper = macos_vision.executable()
    if helper is None:
        raise HTTPException(
            status_code=503,
            detail="macos-vision requires Apple Silicon, macOS 15+, and the Vision helper. "
            "Install a build that includes it, or run 'make vision-helper' in a source checkout.",
        )
    request = _validate_edit(VisionEditRequest, payload)
    if mask_upload is not None:
        raise HTTPException(
            status_code=400, detail="macos-vision does not accept a mask."
        )
    if len(request.images if uploads is None else uploads) != 1:
        raise HTTPException(
            status_code=400, detail="macos-vision requires exactly one image."
        )
    started = time.perf_counter()
    if uploads is None:
        data = await asyncio.to_thread(decode_base64_image, request.images[0])
    else:
        data = await read_upload(uploads[0])
    image = await asyncio.to_thread(decode_image, data)
    task = asyncio.create_task(macos_vision.remove_background(helper, image, request.n))
    try:
        while not task.done():
            done, _ = await asyncio.wait({task}, timeout=1.0)
            if not done and await raw.is_disconnected():
                raise HTTPException(status_code=499, detail="Client disconnected")
        pngs = task.result()
    except macos_vision.OutputTooLargeError as e:
        raise HTTPException(
            status_code=413,
            detail=f"The combined PNG output exceeds {macos_vision.MAX_OUTPUT_BYTES} bytes. "
            "Reduce the input resolution or limit n.",
        ) from e
    except TimeoutError as e:
        raise HTTPException(status_code=504, detail="macOS Vision timed out.") from e
    except (OSError, RuntimeError) as e:
        logger.exception("macOS Vision foreground extraction failed")
        raise HTTPException(
            status_code=500, detail="macOS Vision foreground extraction failed."
        ) from e
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    response = await asyncio.to_thread(_vision_response, pngs, request.response_format)
    get_server_metrics().record_request_complete(
        prompt_tokens=0,
        completion_tokens=0,
        model_id=macos_vision.MODEL_ID,
        request_duration=time.perf_counter() - started,
    )
    return response


async def _dispatch_edit(
    raw: Request,
    payload: object,
    uploads: list[UploadFile] | None = None,
    mask_upload: UploadFile | str | None = None,
) -> ImageGenerationResponse | JSONResponse:
    if isinstance(payload, dict) and payload.get("model") == macos_vision.MODEL_ID:
        return await _edit_vision(raw, payload, uploads, mask_upload)
    if not mflux_available():
        raise HTTPException(status_code=404, detail="Image diffusion requires mflux.")
    if uploads is not None and isinstance(payload, dict) and "accel" in payload:
        try:
            payload["accel"] = json.loads(payload["accel"])
        except ValueError as e:
            raise HTTPException(
                status_code=400, detail="Field 'accel' must be JSON"
            ) from e
    req = _validate_edit(ImageEditRequest, payload)
    if uploads is None:
        refs = [
            decode_image(decode_base64_image(value), f"images[{i}]")
            for i, value in enumerate(req.images)
        ]
        mask = decode_image(decode_base64_image(req.mask), "mask") if req.mask else None
    else:
        refs = [
            decode_image(await read_upload(upload), f"image[{i}]")
            for i, upload in enumerate(uploads)
        ]
        mask = (
            decode_image(await read_upload(mask_upload), "mask")
            if isinstance(mask_upload, UploadFile)
            else None
        )
    if not refs:
        raise HTTPException(
            status_code=400, detail="At least one input image is required."
        )
    if len(refs) > MAX_EDIT_IMAGES:
        raise HTTPException(
            status_code=400, detail=f"At most {MAX_EDIT_IMAGES} input images."
        )
    return await _run(req, raw, references=refs, mask=mask, strength=req.strength)


@router.post("/v1/images/edits", response_model=ImageGenerationResponse)
async def edit_image(raw: Request):
    """Accept multipart uploads or JSON with base64-encoded references."""
    from ..server import _gateway_target, _server_state

    multipart = raw.headers.get("content-type", "").startswith("multipart/form-data")
    if multipart:
        model = (await raw.form()).get("model")
    else:
        try:
            payload = await raw.json()
        except ValueError as e:
            raise HTTPException(status_code=400, detail=f"Invalid JSON body: {e}") from e
        model = payload.get("model") if isinstance(payload, dict) else None
    target = _gateway_target(model if isinstance(model, str) else None, "image")
    if target is not None:
        if multipart:
            return await _server_state.gateway.forward_form(target, "images_edits", raw)
        return await _server_state.gateway.forward_json(
            target, "images_edits", await raw.json()
        )
    if multipart:
        async with raw.form() as form:
            uploads = [
                value
                for key in _FORM_LIST_FIELDS
                for value in form.getlist(key)
                if isinstance(value, UploadFile)
            ]
            fields = {
                key: value
                for key, value in form.multi_items()
                if key not in _FORM_LIST_FIELDS
                and key != "mask"
                and isinstance(value, str)
            }
            return await _dispatch_edit(raw, fields, uploads, form.get("mask"))
    return await _dispatch_edit(raw, payload)


@router.get("/v1/images/models")
async def list_image_models():
    """Show available diffusion models and the opt-in native editor."""
    state = _server_state()
    native = (
        macos_vision.enabled(state.global_settings)
        and macos_vision.executable() is not None
    )
    diffusion = mflux_available()
    if not diffusion and not native:
        raise HTTPException(status_code=404, detail="No image models are available.")
    pool = state.engine_pool if diffusion else None
    if diffusion and pool is None and not native:
        raise HTTPException(status_code=503, detail="Server not initialized")

    out = []
    entries = pool._entries.items() if pool is not None else ()
    for mid, entry in entries:
        if entry.engine_type != "image" or mid == macos_vision.MODEL_ID:
            continue
        adapter = find_adapter(entry.model_path)
        d = adapter.defaults if adapter else None
        out.append(
            {
                "id": mid,
                "adapter": adapter.name if adapter else None,
                "capabilities": adapter.capabilities.as_dict() if adapter else None,
                "loaded": entry.engine is not None,
                "estimated_size": entry.estimated_size,
                "defaults": (
                    {
                        "steps": d.steps,
                        "guidance": d.guidance,
                        "size": f"{d.width}x{d.height}",
                        "max_side": d.max_side,
                        "min_side": d.min_side,
                        "size_multiple": d.size_multiple,
                    }
                    if d
                    else None
                ),
            }
        )
    if native:
        out.append(
            {
                "id": macos_vision.MODEL_ID,
                "adapter": macos_vision.MODEL_ID,
                "capabilities": {
                    "generate": False,
                    "edit": True,
                    "max_references": 1,
                    "mask": False,
                    "strength": False,
                    "background_removal": True,
                },
                "loaded": False,
                "estimated_size": 0,
                "defaults": None,
            }
        )
    return {"object": "list", "data": out}
