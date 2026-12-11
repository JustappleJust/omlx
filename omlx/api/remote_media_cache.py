# SPDX-License-Identifier: Apache-2.0
"""Short-lived on-disk cache for downloaded remote media.

Chat clients resend the whole history every turn, so the same image URLs
arrive again and again. Entries live under ``<ssd cache dir>/_remote_media``
for at most the configured TTL, and the directory is kept under a byte cap by
evicting expired, then least recently used, entries.

Each entry is ``<key>.bin`` (the body) plus ``<key>.json`` (metadata). Keys are
SHA-256 hashes, so URLs never appear in file names.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import os
import tempfile
import threading
import time
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from ..settings import GlobalSettings

logger = logging.getLogger(__name__)

CACHE_DIR_NAME = "_remote_media"


@dataclass
class CacheEntry:
    """Metadata for one cached download."""

    url: str
    kind: str
    mime: str
    size: int
    fresh_until: float
    expires_at: float
    etag: str | None
    last_modified: str | None
    last_access: float


def cache_key(kind: str, url: str) -> str:
    """Return the cache key for ``url`` fetched as ``kind``, ignoring any fragment."""
    normalized = url.strip().split("#", 1)[0]
    return hashlib.sha256(f"{kind}\n{normalized}".encode()).hexdigest()


class RemoteMediaCache:
    """Size- and time-bounded media cache stored in one directory."""

    def __init__(self, root: Path, clock: Callable[[], float] = time.time):
        self.root = root
        self.clock = clock
        self.ttl_seconds = 0.0
        self.max_bytes = 0
        self._lock = threading.Lock()
        self._index: dict[str, CacheEntry] | None = None
        self._total = 0
        self._inflight: dict[str, asyncio.Future] = {}

    def configure(self, ttl_seconds: float, max_bytes: int) -> None:
        """Apply the current settings; trims at the next write."""
        self.ttl_seconds = ttl_seconds
        self.max_bytes = max_bytes

    def _paths(self, key: str) -> tuple[Path, Path]:
        return self.root / f"{key}.bin", self.root / f"{key}.json"

    def _load_index(self) -> dict[str, CacheEntry]:
        if self._index is not None:
            return self._index
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        index: dict[str, CacheEntry] = {}
        now = self.clock()
        for meta_path in self.root.glob("*.json"):
            key = meta_path.stem
            body_path = self.root / f"{key}.bin"
            try:
                entry = CacheEntry(**json.loads(meta_path.read_text()))
                valid = (
                    body_path.stat().st_size == entry.size and entry.expires_at > now
                )
            except (OSError, ValueError, TypeError):
                valid = False
            if valid:
                index[key] = entry
            else:
                self._unlink(key)
        for path in self.root.iterdir():
            if path.stem not in index:
                path.unlink(missing_ok=True)
        self._index = index
        self._total = sum(entry.size for entry in index.values())
        return index

    def _unlink(self, key: str) -> None:
        for path in self._paths(key):
            path.unlink(missing_ok=True)

    def _drop(self, key: str) -> None:
        entry = self._load_index().pop(key, None)
        if entry is not None:
            self._total -= entry.size
        self._unlink(key)

    def _write_atomic(self, path: Path, data: bytes) -> None:
        fd, tmp = tempfile.mkstemp(dir=self.root, prefix=".tmp-")
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
            os.replace(tmp, path)
        except BaseException:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(tmp)
            raise

    def _write_meta(self, key: str, entry: CacheEntry) -> None:
        self._write_atomic(self._paths(key)[1], json.dumps(asdict(entry)).encode())

    def _trim(self, budget: int) -> None:
        index = self._load_index()
        now = self.clock()
        for key in [k for k, e in index.items() if e.expires_at <= now]:
            self._drop(key)
        for key in sorted(index, key=lambda k: index[k].last_access):
            if self._total <= budget:
                break
            self._drop(key)

    def get(self, key: str) -> tuple[CacheEntry, bytes] | None:
        """Return a live entry and its body, or ``None``."""
        with self._lock:
            entry = self._load_index().get(key)
            if entry is None:
                return None
            if entry.expires_at <= self.clock():
                self._drop(key)
                return None
            try:
                body = self._paths(key)[0].read_bytes()
            except OSError:
                self._drop(key)
                return None
            if len(body) != entry.size:
                self._drop(key)
                return None
            entry.last_access = self.clock()
            return entry, body

    def put(
        self,
        key: str,
        url: str,
        kind: str,
        mime: str,
        body: bytes,
        fresh_seconds: float,
        etag: str | None,
        last_modified: str | None,
    ) -> None:
        """Store ``body``; skipped when the cache is off or the body is too large."""
        if self.ttl_seconds <= 0 or len(body) > self.max_bytes // 2:
            return
        now = self.clock()
        entry = CacheEntry(
            url=url,
            kind=kind,
            mime=mime,
            size=len(body),
            fresh_until=now + min(fresh_seconds, self.ttl_seconds),
            expires_at=now + self.ttl_seconds,
            etag=etag,
            last_modified=last_modified,
            last_access=now,
        )
        with self._lock:
            self._drop(key)
            self._trim(self.max_bytes - entry.size)
            body_path, _ = self._paths(key)
            self._write_atomic(body_path, body)
            self._write_meta(key, entry)
            self._index[key] = entry
            self._total += entry.size

    def refresh(self, key: str, fresh_seconds: float) -> None:
        """Extend freshness after a 304, never past the entry's hard expiry."""
        with self._lock:
            entry = self._load_index().get(key)
            if entry is None:
                return
            entry.fresh_until = min(self.clock() + fresh_seconds, entry.expires_at)
            self._write_meta(key, entry)

    def trim(self) -> None:
        """Apply the configured limits now; TTL 0 empties the cache."""
        with self._lock:
            self._trim(self.max_bytes if self.ttl_seconds > 0 else 0)

    def clear(self) -> int:
        """Delete every entry and return how many were removed."""
        with self._lock:
            index = self._load_index()
            count = len(index)
            for key in list(index):
                self._drop(key)
            return count

    async def single_flight(
        self, key: str, load: Callable[[], Awaitable[tuple[str, bytes]]]
    ) -> tuple[str, bytes]:
        """Run ``load`` once for concurrent callers asking for the same key."""
        pending = self._inflight.get(key)
        if pending is not None:
            return await asyncio.shield(pending)
        future = asyncio.get_running_loop().create_future()
        self._inflight[key] = future
        try:
            result = await load()
        except BaseException as exc:
            future.set_exception(exc)
            future.exception()
            raise
        else:
            future.set_result(result)
            return result
        finally:
            del self._inflight[key]


_caches: dict[Path, RemoteMediaCache] = {}


def get_remote_media_cache(global_settings: GlobalSettings) -> RemoteMediaCache:
    """Return the cache that lives in the configured SSD cache directory."""
    root = (
        global_settings.cache.get_ssd_cache_dir(global_settings.base_path)
        / CACHE_DIR_NAME
    )
    cache = _caches.get(root)
    if cache is None:
        cache = _caches[root] = RemoteMediaCache(root)
    return cache


def configured_remote_media_cache(global_settings: GlobalSettings) -> RemoteMediaCache:
    """Return the cache with the current integration limits applied."""
    cache = get_remote_media_cache(global_settings)
    integrations = global_settings.integrations
    cache.configure(
        integrations.remote_media_cache_ttl_minutes * 60,
        integrations.remote_media_cache_max_size_mb * 1024 * 1024,
    )
    return cache
