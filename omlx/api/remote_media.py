# SPDX-License-Identifier: Apache-2.0
"""Download http(s) image and video URLs in API requests into data URIs.

Engines only decode base64 data URIs. When remote media URLs are enabled in
the integration settings, request handlers call :func:`resolve_remote_media`
before the engine sees the request; it fetches every remote URL found in the
request's content parts and rewrites it in place as a data URI.

Fetches only ever reach globally routable addresses. Each host is resolved
once, every address is checked, and the connection is pinned to a checked
address (TLS still verifies the original hostname), so DNS rebinding cannot
redirect a fetch to loopback or the local network. Redirects are followed by
hand and every hop is checked again.
"""

from __future__ import annotations

import asyncio
import base64
import email.utils
import io
import ipaddress
import socket
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from ..exceptions import InvalidRequestError
from ..settings import GlobalSettings
from ..utils.video import DEFAULT_MAX_VIDEO_BYTES
from .remote_media_cache import (
    RemoteMediaCache,
    cache_key,
    configured_remote_media_cache,
)

MAX_REMOTE_URLS_PER_REQUEST = 16
MAX_CONCURRENT_FETCHES = 4
MAX_URL_CHARS = 2048
MAX_REDIRECTS = 3
FETCH_TIMEOUT = httpx.Timeout(10.0, connect=5.0)
TOTAL_FETCH_SECONDS = 30.0

_REDIRECT_STATUSES = {301, 302, 303, 307, 308}
_USER_AGENT = "omlx-media-fetch/1.0"
_NAT64_NETWORK = ipaddress.ip_network("64:ff9b::/96")


@dataclass
class _Download:
    mime: str
    body: bytes
    storable: bool
    fresh_seconds: float
    etag: str | None
    last_modified: str | None


@dataclass
class _Slot:
    url: str
    kind: str  # "image" | "video"
    assign: Callable[[str, str, bytes], None]


def _get(node: Any, key: str) -> Any:
    if isinstance(node, dict):
        return node.get(key)
    return getattr(node, key, None)


def _set(node: Any, key: str, value: Any) -> None:
    if isinstance(node, dict):
        node[key] = value
    else:
        setattr(node, key, value)


def _is_remote(value: Any) -> bool:
    return isinstance(value, str) and value.lstrip()[:8].lower().startswith(
        ("http://", "https://")
    )


def _data_uri(mime: str, payload: bytes) -> str:
    return f"data:{mime};base64,{base64.b64encode(payload).decode('ascii')}"


def _url_slot(node: Any, key: str, kind: str, slots: list[_Slot]) -> None:
    """Register ``node[key]`` when it is a remote URL or holds one in ``.url``."""
    value = _get(node, key)
    if _is_remote(value):
        slots.append(
            _Slot(
                value, kind, lambda mime, data: _set(node, key, _data_uri(mime, data))
            )
        )
        return
    if isinstance(value, (dict, BaseModel)) and _is_remote(_get(value, "url")):
        slots.append(
            _Slot(
                _get(value, "url"),
                kind,
                lambda mime, data: _set(value, "url", _data_uri(mime, data)),
            )
        )


def _anthropic_source_slot(node: Any, slots: list[_Slot]) -> None:
    source = _get(node, "source")
    if not isinstance(source, dict) or source.get("type") != "url":
        return
    if not _is_remote(source.get("url")):
        return

    def assign(mime: str, data: bytes) -> None:
        source.clear()
        source.update(
            type="base64",
            media_type=mime,
            data=base64.b64encode(data).decode("ascii"),
        )

    slots.append(_Slot(source["url"], "image", assign))


def _collect(node: Any, slots: list[_Slot]) -> None:
    if isinstance(node, list):
        for item in node:
            _collect(item, slots)
        return
    if isinstance(node, BaseModel):
        children = [getattr(node, name) for name in type(node).model_fields]
        children.extend((node.model_extra or {}).values())
    elif isinstance(node, dict):
        children = list(node.values())
    else:
        return

    part_type = _get(node, "type")
    _url_slot(node, "image_url", "image", slots)
    _url_slot(node, "video_url", "video", slots)
    _url_slot(node, "input_video", "video", slots)
    _url_slot(node, "image", "image", slots)
    if part_type == "input_image":
        _url_slot(node, "url", "image", slots)
    if part_type == "image":
        _anthropic_source_slot(node, slots)

    for child in children:
        if isinstance(child, (list, dict, BaseModel)):
            _collect(child, slots)


def _check_address(raw: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    ip = ipaddress.ip_address(raw.split("%", 1)[0])
    candidates = [ip]
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            candidates.append(ip.ipv4_mapped)
        if ip.sixtofour is not None:
            candidates.append(ip.sixtofour)
        if ip.teredo is not None:
            candidates.extend(ip.teredo)
        if ip in _NAT64_NETWORK:
            candidates.append(ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF))
    for candidate in candidates:
        if not candidate.is_global or candidate.is_multicast:
            raise InvalidRequestError(
                "Remote media URLs may not point to local or private network "
                "addresses.",
                field="url",
            )
    return ip


async def _resolve_public_address(host: str, port: int) -> str:
    """Resolve ``host`` and return one address, refusing any non-global result."""
    loop = asyncio.get_running_loop()
    try:
        infos = await loop.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (socket.gaierror, OSError) as exc:
        raise InvalidRequestError(
            "Could not resolve the remote media host.", field="url"
        ) from exc
    if not infos:
        raise InvalidRequestError(
            "Could not resolve the remote media host.", field="url"
        )
    addresses = [_check_address(info[4][0]) for info in infos]
    return str(addresses[0])


def _validate_url(url: str, mode: str) -> httpx.URL:
    if len(url) > MAX_URL_CHARS:
        raise InvalidRequestError(
            f"Remote media URLs may be at most {MAX_URL_CHARS} characters.",
            field="url",
        )
    try:
        parsed = httpx.URL(url)
    except httpx.InvalidURL as exc:
        raise InvalidRequestError(
            "Remote media URL is malformed.", field="url"
        ) from exc
    allowed = ("https",) if mode == "https" else ("http", "https")
    if parsed.scheme not in allowed:
        raise InvalidRequestError(
            "This server only accepts https remote media URLs."
            if mode == "https"
            else "Remote media URLs must use http or https.",
            field="url",
        )
    if not parsed.host:
        raise InvalidRequestError("Remote media URL has no host.", field="url")
    if parsed.userinfo:
        raise InvalidRequestError(
            "Remote media URLs with embedded credentials are not allowed.",
            field="url",
        )
    return parsed


def _sniff_image_mime(payload: bytes) -> str:
    try:
        with Image.open(io.BytesIO(payload)) as image:
            image_format = image.format
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidRequestError(
            "Remote image URL did not return a supported image.", field="url"
        ) from exc
    mime = Image.MIME.get(image_format or "")
    if not mime:
        raise InvalidRequestError(
            "Remote image URL did not return a supported image.", field="url"
        )
    return mime


def _content_type(response: httpx.Response) -> str:
    return (response.headers.get("content-type") or "").split(";", 1)[0].strip().lower()


def _cache_policy(headers: httpx.Headers, max_fresh: float) -> tuple[bool, float]:
    """Return (storable, fresh seconds) from the response caching headers."""
    directives: dict[str, str] = {}
    for item in headers.get_list("cache-control", split_commas=True):
        name, _, value = item.strip().partition("=")
        directives[name.strip().lower()] = value.strip().strip('"')
    if "no-store" in directives or "private" in directives:
        return False, 0.0
    if "no-cache" in directives:
        return True, 0.0
    age = float(headers["age"]) if headers.get("age", "").isdigit() else 0.0
    for name in ("s-maxage", "max-age"):
        if directives.get(name, "").isdigit():
            return True, max(0.0, min(float(directives[name]) - age, max_fresh))
    expires = headers.get("expires")
    if expires:
        try:
            expires_at = email.utils.parsedate_to_datetime(expires).timestamp()
            date = email.utils.parsedate_to_datetime(headers["date"]).timestamp()
        except (KeyError, TypeError, ValueError):
            return True, 0.0
        return True, max(0.0, min(expires_at - date - age, max_fresh))
    return True, max_fresh


async def _fetch(
    client: httpx.AsyncClient,
    current: httpx.URL,
    kind: str,
    mode: str,
    max_bytes: int,
    max_fresh: float,
    validators: dict[str, str],
) -> _Download:
    """Download ``current``; an empty body means the server answered 304."""
    for _ in range(MAX_REDIRECTS + 1):
        host = current.raw_host.decode("ascii")
        default_port = 443 if current.scheme == "https" else 80
        address = await _resolve_public_address(host, current.port or default_port)
        request = client.build_request(
            "GET",
            current.copy_with(host=address),
            headers={"Host": current.netloc.decode("ascii"), **validators},
            extensions={"sni_hostname": host},
        )
        response = await client.send(request, stream=True)
        try:
            if response.status_code in _REDIRECT_STATUSES:
                location = response.headers.get("location")
                if not location:
                    raise InvalidRequestError(
                        "Remote media server redirected without a location.",
                        field="url",
                    )
                current = _validate_url(str(current.join(location)), mode)
                continue
            if response.status_code == 304 and validators:
                storable, fresh_seconds = _cache_policy(response.headers, max_fresh)
                return _Download("", b"", storable, fresh_seconds, None, None)
            if response.status_code != 200:
                raise InvalidRequestError(
                    f"Remote media URL returned HTTP {response.status_code}.",
                    field="url",
                )
            content_type = _content_type(response)
            if kind == "video" and not content_type.startswith("video/"):
                raise InvalidRequestError(
                    "Remote video URL did not return a video content type.",
                    field="url",
                )
            if (
                kind == "image"
                and content_type not in ("", "application/octet-stream")
                and (
                    not content_type.startswith("image/")
                    or content_type == "image/svg+xml"
                )
            ):
                raise InvalidRequestError(
                    "Remote image URL did not return a supported image.",
                    field="url",
                )
            declared = response.headers.get("content-length", "")
            if declared.isdigit() and int(declared) > max_bytes:
                raise InvalidRequestError(
                    f"Remote media exceeds the {max_bytes} byte limit.", field="url"
                )
            body = bytearray()
            async for chunk in response.aiter_bytes():
                body.extend(chunk)
                if len(body) > max_bytes:
                    raise InvalidRequestError(
                        f"Remote media exceeds the {max_bytes} byte limit.",
                        field="url",
                    )
        finally:
            await response.aclose()
        if not body:
            raise InvalidRequestError("Remote media URL returned no data.", field="url")
        payload = bytes(body)
        storable, fresh_seconds = _cache_policy(response.headers, max_fresh)
        return _Download(
            mime=_sniff_image_mime(payload) if kind == "image" else content_type,
            body=payload,
            storable=storable,
            fresh_seconds=fresh_seconds,
            etag=response.headers.get("etag"),
            last_modified=response.headers.get("last-modified"),
        )
    raise InvalidRequestError(
        f"Remote media URL redirected more than {MAX_REDIRECTS} times.", field="url"
    )


async def _load(
    cache: RemoteMediaCache,
    client: httpx.AsyncClient,
    url: str,
    kind: str,
    mode: str,
    max_bytes: int,
) -> tuple[str, bytes]:
    parsed = _validate_url(url.strip(), mode)
    max_fresh = cache.ttl_seconds
    if max_fresh <= 0:
        download = await _fetch(client, parsed, kind, mode, max_bytes, 0.0, {})
        return download.mime, download.body
    key = cache_key(kind, url)

    async def load() -> tuple[str, bytes]:
        cached = None
        validators: dict[str, str] = {}
        hit = await asyncio.to_thread(cache.get, key)
        if hit is not None and hit[0].size <= max_bytes:
            entry, body = hit
            try:
                cached = (
                    _sniff_image_mime(body) if kind == "image" else entry.mime,
                    body,
                )
            except InvalidRequestError:
                cached = None
            if cached is not None and entry.fresh_until > cache.clock():
                return cached
            if cached is not None and entry.etag:
                validators["If-None-Match"] = entry.etag
            if cached is not None and entry.last_modified:
                validators["If-Modified-Since"] = entry.last_modified
        download = await _fetch(
            client, parsed, kind, mode, max_bytes, max_fresh, validators
        )
        if not download.body:
            await asyncio.to_thread(cache.refresh, key, download.fresh_seconds)
            return cached
        if download.storable:
            await asyncio.to_thread(
                cache.put,
                key,
                url,
                kind,
                download.mime,
                download.body,
                download.fresh_seconds,
                download.etag,
                download.last_modified,
            )
        return download.mime, download.body

    return await cache.single_flight(key, load)


async def resolve_remote_media(
    root: Any,
    global_settings: GlobalSettings | None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> None:
    """Replace remote image/video URLs under ``root`` with data URIs, in place.

    Does nothing when remote media URLs are disabled or no settings are loaded;
    the engine then rejects the URL as it always has.
    """
    if global_settings is None:
        return
    integrations = global_settings.integrations
    mode = integrations.remote_media_url_mode
    if mode == "disabled":
        return
    slots: list[_Slot] = []
    _collect(root, slots)
    if not slots:
        return
    if len(slots) > MAX_REMOTE_URLS_PER_REQUEST:
        raise InvalidRequestError(
            f"A request may contain at most {MAX_REMOTE_URLS_PER_REQUEST} remote "
            "media URLs.",
            field="url",
        )

    remote_limit = integrations.remote_media_max_size_mb * 1024 * 1024
    limits = {
        "image": min(remote_limit, global_settings.server.max_image_upload_bytes()),
        "video": min(remote_limit, DEFAULT_MAX_VIDEO_BYTES),
    }
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_FETCHES)
    cache = configured_remote_media_cache(global_settings)

    async with httpx.AsyncClient(
        transport=transport,
        timeout=FETCH_TIMEOUT,
        follow_redirects=False,
        trust_env=False,
        headers={"User-Agent": _USER_AGENT},
    ) as client:

        async def fetch(slot: _Slot) -> tuple[str, bytes]:
            async with semaphore:
                try:
                    async with asyncio.timeout(TOTAL_FETCH_SECONDS):
                        return await _load(
                            cache, client, slot.url, slot.kind, mode, limits[slot.kind]
                        )
                except TimeoutError as exc:
                    raise InvalidRequestError(
                        "Remote media URL timed out.", field="url"
                    ) from exc
                except httpx.HTTPError as exc:
                    raise InvalidRequestError(
                        "Could not download the remote media URL.", field="url"
                    ) from exc

        results = await asyncio.gather(
            *(fetch(slot) for slot in slots), return_exceptions=True
        )

    for result in results:
        if isinstance(result, BaseException):
            raise result
    for slot, (mime, payload) in zip(slots, results):
        slot.assign(mime, payload)
