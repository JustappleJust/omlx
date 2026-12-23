# SPDX-License-Identifier: Apache-2.0
"""Incremental Server-Sent Events parser."""


class SSEParser:
    """Split a byte stream into (event, data) pairs.

    ``event`` is None when the frame had no ``event:`` line. Comment lines
    and ids are ignored.
    """

    def __init__(self) -> None:
        self._buffer = b""
        self._event: str | None = None
        self._data: list[str] = []

    def feed(self, chunk: bytes) -> list[tuple[str | None, str]]:
        """Consume bytes and return every frame they complete."""
        self._buffer += chunk
        frames: list[tuple[str | None, str]] = []
        while True:
            newline = self._buffer.find(b"\n")
            if newline < 0:
                return frames
            line = self._buffer[:newline].rstrip(b"\r").decode("utf-8")
            self._buffer = self._buffer[newline + 1 :]
            frame = self._line(line)
            if frame is not None:
                frames.append(frame)

    def close(self) -> list[tuple[str | None, str]]:
        """Return the last frame of a stream that did not end with a blank line."""
        frames = self.feed(b"\n") if self._buffer else []
        frame = self._line("")
        if frame is not None:
            frames.append(frame)
        return frames

    def _line(self, line: str) -> tuple[str | None, str] | None:
        if not line:
            if not self._data:
                self._event = None
                return None
            frame = (self._event, "\n".join(self._data))
            self._event = None
            self._data = []
            return frame
        if line.startswith(":"):
            return None
        name, _, value = line.partition(":")
        value = value.removeprefix(" ")
        if name == "event":
            self._event = value
        elif name == "data":
            self._data.append(value)
        return None
