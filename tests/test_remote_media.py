# SPDX-License-Identifier: Apache-2.0
"""Tests for downloading remote image/video URLs into data URIs."""

import base64
import io
import socket
from pathlib import Path

import httpx
import pytest
from PIL import Image

from omlx.api.openai_models import ContentPart, ImageURL, Message
from omlx.api.remote_media import resolve_remote_media
from omlx.api.remote_media_cache import _caches, configured_remote_media_cache
from omlx.exceptions import InvalidRequestError
from omlx.settings import GlobalSettings

PUBLIC_IP = "93.184.215.14"


def _png_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (2, 2), "red").save(buffer, format="PNG")
    return buffer.getvalue()


PNG = _png_bytes()


_base_path: list[Path] = []


@pytest.fixture(autouse=True)
def _isolated_base_path(tmp_path):
    _base_path[:] = [tmp_path]
    yield
    _caches.clear()


def _settings(
    mode: str = "https", max_mb: int = 20, ttl_minutes: int = 0, cache_mb: int = 1024
) -> GlobalSettings:
    settings = GlobalSettings(base_path=_base_path[0])
    settings.integrations.remote_media_url_mode = mode
    settings.integrations.remote_media_max_size_mb = max_mb
    settings.integrations.remote_media_cache_ttl_minutes = ttl_minutes
    settings.integrations.remote_media_cache_max_size_mb = cache_mb
    return settings


@pytest.fixture
def dns(monkeypatch):
    """Map hostnames to fixed addresses instead of real DNS."""
    table = {"img.example.com": PUBLIC_IP}

    def fake_getaddrinfo(host, port, *args, **kwargs):
        address = table.get(host, host)
        family = socket.AF_INET6 if ":" in address else socket.AF_INET
        return [(family, socket.SOCK_STREAM, 6, "", (address, port))]

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
    return table


def _image_message(url: str) -> list[Message]:
    return [
        Message(
            role="user",
            content=[ContentPart(type="image_url", image_url=ImageURL(url=url))],
        )
    ]


def _serve(handler):
    seen: list[httpx.Request] = []

    def wrapped(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    return httpx.MockTransport(wrapped), seen


def _png_response(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, headers={"content-type": "image/png"}, content=PNG)


async def test_disabled_mode_leaves_url_untouched(dns):
    transport, seen = _serve(_png_response)
    messages = _image_message("https://img.example.com/a.png")
    await resolve_remote_media(messages, _settings("disabled"), transport)
    assert messages[0].content[0].image_url.url == "https://img.example.com/a.png"
    assert seen == []


async def test_https_url_is_pinned_and_inlined(dns):
    transport, seen = _serve(_png_response)
    messages = _image_message("https://img.example.com/a.png?x=1")
    await resolve_remote_media(messages, _settings("https"), transport)

    expected = "data:image/png;base64," + base64.b64encode(PNG).decode()
    assert messages[0].content[0].image_url.url == expected
    assert str(seen[0].url) == f"https://{PUBLIC_IP}/a.png?x=1"
    assert seen[0].headers["host"] == "img.example.com"
    assert seen[0].extensions["sni_hostname"] == "img.example.com"


async def test_https_only_mode_rejects_http(dns):
    transport, seen = _serve(_png_response)
    with pytest.raises(InvalidRequestError, match="only accepts https"):
        await resolve_remote_media(
            _image_message("http://img.example.com/a.png"),
            _settings("https"),
            transport,
        )
    assert seen == []


@pytest.mark.parametrize(
    "address",
    [
        "127.0.0.1",
        "10.1.2.3",
        "192.168.1.10",
        "169.254.169.254",
        "100.64.0.1",
        "0.0.0.0",
        "::1",
        "fd00::1",
        "::ffff:127.0.0.1",
        "64:ff9b::7f00:1",
        "2002:7f00:1::",
    ],
)
async def test_private_addresses_are_blocked(dns, address):
    dns["img.example.com"] = address
    transport, seen = _serve(_png_response)
    with pytest.raises(InvalidRequestError, match="local or private"):
        await resolve_remote_media(
            _image_message("http://img.example.com/a.png"),
            _settings("http_https"),
            transport,
        )
    assert seen == []


async def test_redirect_to_private_host_is_blocked(dns):
    dns["internal.example.com"] = "10.0.0.5"

    def handler(request):
        if request.headers["host"] == "img.example.com":
            return httpx.Response(
                302, headers={"location": "https://internal.example.com/x.png"}
            )
        return _png_response(request)

    transport, seen = _serve(handler)
    with pytest.raises(InvalidRequestError, match="local or private"):
        await resolve_remote_media(
            _image_message("https://img.example.com/a.png"), _settings(), transport
        )
    assert len(seen) == 1


async def test_redirect_downgrade_to_http_is_blocked_in_https_mode(dns):
    transport, _ = _serve(
        lambda request: httpx.Response(
            301, headers={"location": "http://img.example.com/a.png"}
        )
    )
    with pytest.raises(InvalidRequestError, match="only accepts https"):
        await resolve_remote_media(
            _image_message("https://img.example.com/a.png"), _settings(), transport
        )


async def test_body_over_size_limit_is_rejected(dns):
    transport, _ = _serve(
        lambda request: httpx.Response(
            200,
            headers={"content-type": "image/png"},
            content=b"\0" * (1024 * 1024 + 1),
        )
    )
    with pytest.raises(InvalidRequestError, match="exceeds the 1048576 byte limit"):
        await resolve_remote_media(
            _image_message("https://img.example.com/a.png"),
            _settings(max_mb=1),
            transport,
        )


@pytest.mark.parametrize(
    ("content_type", "body"),
    [
        ("image/svg+xml", b"<svg xmlns='http://www.w3.org/2000/svg'/>"),
        ("text/html", PNG),
        ("image/png", b"not an image"),
    ],
)
async def test_non_image_responses_are_rejected(dns, content_type, body):
    transport, _ = _serve(
        lambda request: httpx.Response(
            200, headers={"content-type": content_type}, content=body
        )
    )
    with pytest.raises(InvalidRequestError, match="supported image"):
        await resolve_remote_media(
            _image_message("https://img.example.com/a.png"), _settings(), transport
        )


async def test_anthropic_url_source_becomes_base64(dns):
    transport, _ = _serve(_png_response)
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {"type": "url", "url": "https://img.example.com/a"},
                }
            ],
        }
    ]
    await resolve_remote_media(messages, _settings(), transport)
    assert messages[0]["content"][0]["source"] == {
        "type": "base64",
        "media_type": "image/png",
        "data": base64.b64encode(PNG).decode(),
    }


async def test_too_many_urls_are_rejected_before_fetching(dns):
    transport, seen = _serve(_png_response)
    parts = [
        {"type": "input_image", "image_url": f"https://img.example.com/{i}.png"}
        for i in range(17)
    ]
    with pytest.raises(InvalidRequestError, match="at most 16"):
        await resolve_remote_media(
            [{"role": "user", "content": parts}], _settings(), transport
        )
    assert seen == []


def _counting_png(headers: dict[str, str] | None = None, not_modified: bool = False):
    def handler(request):
        if not_modified and "if-none-match" in request.headers:
            return httpx.Response(304, headers=headers or {})
        return httpx.Response(
            200, headers={"content-type": "image/png", **(headers or {})}, content=PNG
        )

    return _serve(handler)


async def _resolve(url, settings, transport):
    messages = _image_message(url)
    await resolve_remote_media(messages, settings, transport)
    return messages[0].content[0].image_url.url


async def test_cache_hit_skips_network(dns):
    transport, seen = _counting_png()
    settings = _settings(ttl_minutes=60)
    first = await _resolve("https://img.example.com/a.png", settings, transport)
    second = await _resolve("https://img.example.com/a.png#frag", settings, transport)
    assert first == second == "data:image/png;base64," + base64.b64encode(PNG).decode()
    assert len(seen) == 1
    assert sorted(
        p.suffix for p in (_base_path[0] / "cache/_remote_media").iterdir()
    ) == [
        ".bin",
        ".json",
    ]


@pytest.mark.parametrize("cache_control", ["no-store", "private, max-age=600"])
async def test_uncacheable_responses_are_refetched(dns, cache_control):
    transport, seen = _counting_png({"cache-control": cache_control})
    settings = _settings(ttl_minutes=60)
    for _ in range(2):
        await _resolve("https://img.example.com/a.png", settings, transport)
    assert len(seen) == 2


async def test_stale_entry_is_revalidated_with_etag(dns):
    transport, seen = _counting_png(
        {"cache-control": "max-age=0", "etag": '"v1"'}, not_modified=True
    )
    settings = _settings(ttl_minutes=60)
    await _resolve("https://img.example.com/a.png", settings, transport)
    url = await _resolve("https://img.example.com/a.png", settings, transport)
    assert url == "data:image/png;base64," + base64.b64encode(PNG).decode()
    assert [r.headers.get("if-none-match") for r in seen] == [None, '"v1"']


async def test_hard_ttl_caps_http_max_age(dns):
    transport, seen = _counting_png({"cache-control": "max-age=86400"})
    settings = _settings(ttl_minutes=1)
    cache = configured_remote_media_cache(settings)
    now = [1000.0]
    cache.clock = lambda: now[0]
    await _resolve("https://img.example.com/a.png", settings, transport)
    now[0] += 59
    await _resolve("https://img.example.com/a.png", settings, transport)
    now[0] += 2
    await _resolve("https://img.example.com/a.png", settings, transport)
    assert len(seen) == 2


async def test_size_cap_evicts_least_recently_used(dns):
    settings = _settings(ttl_minutes=60)
    cache = configured_remote_media_cache(settings)
    cache.configure(60, 2 * len(PNG) + 1)
    now = [0.0]
    cache.clock = lambda: now[0]
    for name in ("a", "b"):
        now[0] += 1
        cache.put(name, name, "image", "image/png", PNG, 60, None, None)
    now[0] += 1
    assert cache.get("a") is not None
    cache.put("c", "c", "image", "image/png", PNG, 60, None, None)
    assert sorted(cache._index) == ["a", "c"]
    cache.put("big", "big", "image", "image/png", PNG * 2, 60, None, None)
    assert "big" not in cache._index


async def test_https_mode_does_not_serve_cached_http_url(dns):
    transport, seen = _counting_png()
    await _resolve(
        "http://img.example.com/a.png",
        _settings("http_https", ttl_minutes=60),
        transport,
    )
    with pytest.raises(InvalidRequestError, match="only accepts https"):
        await _resolve(
            "http://img.example.com/a.png",
            _settings("https", ttl_minutes=60),
            transport,
        )
    assert len(seen) == 1


async def test_duplicate_urls_in_one_request_fetch_once(dns):
    transport, seen = _counting_png()
    parts = [
        {"type": "input_image", "image_url": "https://img.example.com/a.png"}
        for _ in range(4)
    ]
    await resolve_remote_media(
        [{"role": "user", "content": parts}], _settings(ttl_minutes=60), transport
    )
    assert len(seen) == 1
    assert len({part["image_url"] for part in parts}) == 1


def test_corrupt_entries_are_dropped_on_load():
    settings = _settings(ttl_minutes=60)
    root = _base_path[0] / "cache/_remote_media"
    root.mkdir(parents=True)
    (root / "bad.json").write_text("{not json")
    (root / "bad.bin").write_bytes(PNG)
    (root / ".tmp-leftover").write_bytes(b"x")
    cache = configured_remote_media_cache(settings)
    assert cache.get("bad") is None
    assert list(root.iterdir()) == []
