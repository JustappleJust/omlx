# SPDX-License-Identifier: Apache-2.0
"""Image route contracts without loading diffusion checkpoints."""

import asyncio
import base64
import io
import sys
from contextlib import asynccontextmanager
from functools import partial
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont

import omlx.api.image_routes as routes
from omlx.api.image_models import parse_size
from omlx.engine.image_gen import ImageGenEngine
from omlx.exceptions import SchedulerQueueFullError
from omlx.settings import GlobalSettings
from omlx.utils import macos_vision
from tests.test_image_engine import FakeAdapter


class EditFakeAdapter(FakeAdapter):
    from omlx.image_gen.base import ImageCapabilities as _C

    capabilities = _C(generate=True, edit=True, max_references=2, mask=True, strength=True)

    def generate(self, model, params, on_step, plan=None):
        self.last = params
        return super().generate(model, params, on_step, plan)


@pytest.fixture
def client(monkeypatch):
    engine = ImageGenEngine("/models/fake", adapter=FakeAdapter())
    editor = ImageGenEngine("/models/editor", adapter=EditFakeAdapter())
    state = {"started": False}

    @asynccontextmanager
    async def fake_acquire(model, needs_edit=False):
        if model == "missing":
            raise HTTPException(status_code=404, detail="not found")
        if model == "llm":
            raise HTTPException(status_code=400, detail="not an image model")
        if not state["started"]:
            await engine.start()
            await editor.start()
            state["started"] = True
        yield (editor if model == "editor" else engine), model

    class _State:
        oq_manager = None
        settings_manager = None
        engine_pool = None

    monkeypatch.setattr(routes, "_acquire", fake_acquire)
    monkeypatch.setattr(routes, "_server_state", lambda: _State())
    monkeypatch.setattr(routes, "mflux_available", lambda: True)
    app = FastAPI()
    app.include_router(routes.router)
    app.include_router(routes.generation_router)

    @app.exception_handler(SchedulerQueueFullError)
    async def _queue_full(request, exc):
        return JSONResponse(
            status_code=503,
            content={"error": {"message": str(exc)}},
            headers={"Retry-After": "1"},
        )

    return TestClient(app), engine


def test_generate_b64(client):
    c, _ = client
    r = c.post(
        "/v1/images/generations",
        json={"model": "fake", "prompt": "a fox", "size": "640x384", "seed": 3, "n": 2},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["size"] == "640x384"
    assert [d["seed"] for d in body["data"]] == [3, 4]
    img = Image.open(io.BytesIO(base64.b64decode(body["data"][0]["b64_json"])))
    assert img.size == (640, 384)
    assert body["usage"]["steps"] == 4


def test_url_response_and_defaults(client):
    c, _ = client
    r = c.post(
        "/v1/images/generations",
        json={"model": "fake", "prompt": "x", "response_format": "url", "quality": "hd"},
    )
    assert r.status_code == 200
    d = r.json()
    assert d["size"] == "512x512"
    assert d["data"][0]["url"].startswith("data:image/png;base64,")


def test_errors(client):
    c, _ = client
    assert c.post("/v1/images/generations", json={"model": "missing", "prompt": "x"}).status_code == 404
    assert c.post("/v1/images/generations", json={"model": "llm", "prompt": "x"}).status_code == 400
    assert c.post("/v1/images/generations", json={"model": "fake", "prompt": "x", "size": "big"}).status_code == 422
    assert c.post("/v1/images/generations", json={"model": "fake", "prompt": ""}).status_code == 422
    assert c.post("/v1/images/generations", json={"model": "fake", "prompt": "x", "steps": 500}).status_code == 422


def test_parse_size():
    assert parse_size("1024x768") == (1024, 768)
    assert parse_size(" 512 X 512 ") == (512, 512)
    with pytest.raises(ValueError):
        parse_size("1024")


def _png(size=(640, 480), color=(0, 128, 255), mode="RGB") -> bytes:
    buf = io.BytesIO()
    Image.new(mode, size, color).save(buf, format="PNG")
    return buf.getvalue()


def test_edit_multipart_multiple_images_and_mask(client):
    c, _ = client
    files = [
        ("image[]", ("a.png", _png(), "image/png")),
        ("image[]", ("b.png", _png((320, 320)), "image/png")),
        ("mask", ("m.png", _png((640, 480), 255, "L"), "image/png")),
    ]
    r = c.post(
        "/v1/images/edits",
        data={"model": "editor", "prompt": "make it red", "seed": "9", "strength": "0.8"},
        files=files,
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["usage"]["references"] == 2
    assert body["size"] == "640x480"  # canvas follows the first reference


def test_edit_json_base64_and_data_url(client):
    c, _ = client
    b64 = base64.b64encode(_png()).decode()
    r = c.post(
        "/v1/images/edits",
        json={"model": "editor", "prompt": "x", "images": [f"data:image/png;base64,{b64}"], "size": "512x512"},
    )
    assert r.status_code == 200, r.text
    assert r.json()["size"] == "512x512"


def test_edit_errors(client):
    c, _ = client
    b64 = base64.b64encode(_png()).decode()
    # model without edit support
    r = c.post("/v1/images/edits", json={"model": "fake", "prompt": "x", "images": [b64]})
    assert r.status_code == 400 and "edit" in r.text
    # no images
    assert c.post("/v1/images/edits", json={"model": "editor", "prompt": "x"}).status_code == 400
    # too many for the model
    r = c.post("/v1/images/edits", json={"model": "editor", "prompt": "x", "images": [b64] * 3})
    assert r.status_code == 400
    # not an image / not base64
    assert c.post("/v1/images/edits", json={"model": "editor", "prompt": "x", "images": ["@@@"]}).status_code == 400
    junk = base64.b64encode(b"not an image").decode()
    assert c.post("/v1/images/edits", json={"model": "editor", "prompt": "x", "images": [junk]}).status_code == 400
    # lossy accel the model does not implement
    r = c.post(
        "/v1/images/edits",
        json={"model": "editor", "prompt": "x", "images": [b64], "accel": {"step_cache": True}},
    )
    assert r.status_code == 400


def test_edit_rejects_decompression_bomb(client, monkeypatch):
    import omlx.api.image_io as io_mod

    monkeypatch.setattr(io_mod, "MAX_IMAGE_PIXELS", 1000)
    c, _ = client
    b64 = base64.b64encode(_png((100, 100))).decode()
    r = c.post("/v1/images/edits", json={"model": "editor", "prompt": "x", "images": [b64]})
    assert r.status_code == 400 and "pixel limit" in r.text


def test_queue_full_maps_to_503(client, monkeypatch):
    c, engine = client

    async def full(*args, **kwargs):
        raise SchedulerQueueFullError(2, 2)

    monkeypatch.setattr(engine, "generate", full)
    r = c.post("/v1/images/generations", json={"model": "fake", "prompt": "x"})
    assert r.status_code == 503
    assert r.headers["retry-after"] == "1"


@pytest.fixture
def vision(tmp_path, monkeypatch):
    from omlx import server

    settings = GlobalSettings(base_path=tmp_path)
    monkeypatch.setattr(server._server_state, "global_settings", settings)
    monkeypatch.setattr(server._server_state, "engine_pool", None)
    monkeypatch.setattr(server._server_state, "api_key", "vision-test-key")
    monkeypatch.setattr(routes, "mflux_available", lambda: False)
    monkeypatch.setattr(macos_vision, "executable", lambda: tmp_path / "helper")
    pngs = [_png((i, i + 1), (50, 100, 150, 200), "RGBA") for i in range(3, 13)]

    async def extract(helper, image, n):
        return pngs[:n]

    monkeypatch.setattr(macos_vision, "remove_background", extract)
    client = TestClient(server.app, headers={"Authorization": "Bearer vision-test-key"})
    return SimpleNamespace(client=client, settings=settings, pngs=pngs)


def _vision_body(**fields):
    return {
        "model": "macos-vision",
        "images": [base64.b64encode(_png((10, 10))).decode("ascii")],
        **fields,
    }


def test_vision_setting_controls_dispatch_and_discovery(vision, monkeypatch):
    from omlx.admin import routes as admin_routes

    client = vision.client
    path = "/v1/images/edits"
    assert (
        client.post(
            path, json=_vision_body(), headers={"Authorization": "Bearer wrong"}
        ).status_code
        == 401
    )
    assert client.post(path, json=_vision_body()).status_code == 404
    assert client.get("/v1/models/macos-vision").status_code == 404
    assert client.get("/v1/images/models").status_code == 404

    monkeypatch.setattr(admin_routes, "_get_global_settings", lambda: vision.settings)
    response = asyncio.run(
        admin_routes.update_global_settings(
            request=admin_routes.GlobalSettingsRequest(macos_vision_enabled=True),
            is_admin=True,
        )
    )
    assert response["success"] is True
    assert "integrations" in response["runtime_applied"]
    assert (
        GlobalSettings.load(
            base_path=vision.settings.base_path
        ).integrations.macos_vision_enabled
        is True
    )
    assert client.get("/v1/models/macos-vision").json()["model_type"] == "image"
    (model,) = client.get("/v1/images/models").json()["data"]
    assert model["id"] == "macos-vision"
    assert model["capabilities"] == {
        "generate": False,
        "edit": True,
        "max_references": 1,
        "mask": False,
        "strength": False,
        "background_removal": True,
    }
    assert client.post(path, json=_vision_body()).status_code == 200
    assert (
        client.post(path, json=_vision_body(model="editor", prompt="x")).status_code
        == 404
    )

    monkeypatch.setattr(macos_vision, "executable", lambda: None)
    assert client.post(path, json=_vision_body()).status_code == 503
    assert client.get("/v1/models/macos-vision").status_code == 404


@pytest.mark.parametrize("n,count", [(None, 10), (1, 1), (9, 9), (12, 10)])
def test_vision_returns_up_to_n_distinct_pngs(vision, n, count):
    vision.settings.integrations.macos_vision_enabled = True
    if n is None:
        src = _vision_body()["images"][0]
        response = vision.client.post(
            "/v1/images/edits",
            json=_vision_body(
                images=[f"data:image/png;base64,{src}"], response_format="url"
            ),
        )
    else:
        response = vision.client.post(
            "/v1/images/edits",
            data={"model": "macos-vision", "n": str(n)},
            files={"image[]": ("input.png", _png((10, 10)), "image/png")},
        )
    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == {"created", "data", "output_format"}
    assert body["output_format"] == "png"
    expected = [base64.b64encode(png).decode("ascii") for png in vision.pngs[:count]]
    if n is None:
        assert body["data"] == [
            {"url": f"data:image/png;base64,{b64}"} for b64 in expected
        ]
    else:
        assert body["data"] == [{"b64_json": b64} for b64 in expected]


def test_vision_no_instances(vision):
    vision.settings.integrations.macos_vision_enabled = True
    vision.pngs.clear()
    response = vision.client.post("/v1/images/edits", json=_vision_body())
    assert response.status_code == 200
    assert response.json()["data"] == []


@pytest.mark.parametrize("n", [0, -1, 1.5, True, "1.0"])
def test_vision_rejects_invalid_limits(vision, n):
    vision.settings.integrations.macos_vision_enabled = True
    response = vision.client.post("/v1/images/edits", json=_vision_body(n=n))
    assert response.status_code == 422


def test_vision_rejects_wrong_image_count_or_format(vision, monkeypatch):
    from omlx.api import image_io

    vision.settings.integrations.macos_vision_enabled = True
    path = "/v1/images/edits"
    assert vision.client.post(path, json=_vision_body(images=[])).status_code == 400
    assert (
        vision.client.post(path, json=_vision_body(images=["@@@", "@@@"])).status_code
        == 400
    )
    assert (
        vision.client.post(path, json=_vision_body(images=["@@@"])).status_code == 400
    )
    assert vision.client.post(path, json=_vision_body(mask="@@@")).status_code == 422
    assert (
        vision.client.post(path, json=_vision_body(output_format="jpeg")).status_code
        == 422
    )
    assert (
        vision.client.post(path, json=_vision_body(size="1024x1024")).status_code == 422
    )
    monkeypatch.setattr(image_io, "MAX_IMAGE_PIXELS", 1)
    assert vision.client.post(path, json=_vision_body()).status_code == 400
    monkeypatch.setattr(image_io, "MAX_IMAGE_BYTES", 1)
    assert vision.client.post(path, json=_vision_body()).status_code == 413


@pytest.mark.parametrize(
    "error,status",
    [("", 504), ("raise SystemExit(2)\n", 413), ("raise SystemExit(1)\n", 500)],
)
def test_vision_helper_failures_release_temp_files(
    tmp_path, monkeypatch, error, status
):
    from omlx import server

    settings = GlobalSettings(base_path=tmp_path)
    settings.integrations.macos_vision_enabled = True
    helper = tmp_path / "helper"
    helper.write_text(
        f"#!{sys.executable}\n" + (error or "import signal\nsignal.pause()\n")
    )
    helper.chmod(0o700)
    downloads = tmp_path / "work"
    downloads.mkdir()
    monkeypatch.setattr(server._server_state, "global_settings", settings)
    monkeypatch.setattr(server._server_state, "api_key", None)
    monkeypatch.setattr(macos_vision, "executable", lambda: helper)
    monkeypatch.setattr(
        macos_vision, "TemporaryDirectory", partial(TemporaryDirectory, dir=downloads)
    )
    monkeypatch.setattr(macos_vision, "_TIMEOUT_SECONDS", 0.5)
    response = TestClient(server.app).post("/v1/images/edits", json=_vision_body())
    assert response.status_code == status, response.text
    assert list(downloads.iterdir()) == []


@pytest.mark.integration
async def test_native_vision_crops_to_final_nonzero_alpha():
    helper = macos_vision.executable()
    if helper is None:
        pytest.skip("Requires a supported Mac and a built macOS Vision helper")
    font = ImageFont.truetype("/System/Library/Fonts/Apple Color Emoji.ttc", 160)
    size = (750, 300)
    subjects = Image.new("RGBA", size)
    draw = ImageDraw.Draw(subjects)
    for x, glyph in [(10, "🐈"), (240, "🪴"), (480, "🧸")]:
        draw.text((x, 32), glyph, font=font, embedded_color=True)
    image = Image.new("RGBA", size, (255, 255, 255, 1))
    image.alpha_composite(subjects)

    cutouts = await macos_vision.remove_background(helper, image, None)
    assert len(cutouts) >= 2
    assert await macos_vision.remove_background(helper, image, 1) == cutouts[:1]
    for png in cutouts:
        with Image.open(io.BytesIO(png)) as result:
            alpha = result.getchannel("A")
            assert alpha.getbbox() == (0, 0, *result.size)
            assert alpha.getextrema()[0] == 0
