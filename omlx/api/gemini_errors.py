# SPDX-License-Identifier: Apache-2.0
"""Error responses for the Gemini-compatible API."""

_STATUS_NAMES = {
    400: "INVALID_ARGUMENT",
    401: "UNAUTHENTICATED",
    403: "PERMISSION_DENIED",
    404: "NOT_FOUND",
    405: "UNIMPLEMENTED",
    408: "DEADLINE_EXCEEDED",
    409: "ABORTED",
    413: "RESOURCE_EXHAUSTED",
    415: "INVALID_ARGUMENT",
    422: "INVALID_ARGUMENT",
    429: "RESOURCE_EXHAUSTED",
    499: "CANCELLED",
    500: "INTERNAL",
    501: "UNIMPLEMENTED",
    502: "UNAVAILABLE",
    503: "UNAVAILABLE",
    504: "DEADLINE_EXCEEDED",
    507: "RESOURCE_EXHAUSTED",
}


def is_gemini_path(path: str) -> bool:
    """Return whether the path is under the Gemini API prefix."""
    return path == "/v1beta" or path.startswith("/v1beta/")


def gemini_error_body(message, status_code: int) -> dict:
    """Build a Gemini-compatible HTTP error body."""
    return {
        "error": {
            "code": status_code,
            "message": str(message),
            "status": _STATUS_NAMES.get(status_code, "UNKNOWN"),
        }
    }
