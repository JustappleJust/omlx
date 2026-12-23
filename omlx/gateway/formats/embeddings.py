# SPDX-License-Identifier: Apache-2.0
"""Embedding requests between the OpenAI and Gemini formats."""

import base64
import struct


def _texts(value: object) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        return list(value)
    raise ValueError("Only text embedding input can be converted between formats")


def openai_to_gemini_request(body: dict, model: str) -> dict:
    """Build a batchEmbedContents body from an OpenAI embeddings request."""
    resource = f"models/{model}"
    requests = []
    for text in _texts(body.get("input")):
        request: dict = {"model": resource, "content": {"parts": [{"text": text}]}}
        if body.get("dimensions"):
            request["outputDimensionality"] = body["dimensions"]
        requests.append(request)
    return {"requests": requests}


def _encode(vector: list[float], encoding_format: str | None) -> list[float] | str:
    if encoding_format != "base64":
        return vector
    return base64.b64encode(struct.pack(f"<{len(vector)}f", *vector)).decode()


def gemini_to_openai_response(
    data: dict, model: str, encoding_format: str | None
) -> dict:
    """Serialize a batchEmbedContents response as an OpenAI embeddings response."""
    tokens = (data.get("usageMetadata") or {}).get("promptTokenCount") or 0
    return {
        "object": "list",
        "model": model,
        "data": [
            {
                "object": "embedding",
                "index": index,
                "embedding": _encode(item["values"], encoding_format),
            }
            for index, item in enumerate(data.get("embeddings") or [])
        ],
        "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
    }


def _content_text(content: dict) -> str:
    texts = []
    for part in content.get("parts") or []:
        if "text" not in part:
            raise ValueError("Only text embedding input can be converted between formats")
        texts.append(part["text"])
    return "".join(texts)


def gemini_to_openai_request(requests: list[dict], model: str) -> dict:
    """Build an OpenAI embeddings body from Gemini embed requests."""
    body: dict = {
        "model": model,
        "input": [_content_text(r.get("content") or {}) for r in requests],
        "encoding_format": "float",
    }
    sizes = {r.get("outputDimensionality") for r in requests}
    if len(sizes) == 1 and None not in sizes:
        body["dimensions"] = sizes.pop()
    return body


def openai_to_gemini_response(data: dict, *, batch: bool) -> dict:
    """Serialize an OpenAI embeddings response as a Gemini embed response."""
    vectors = [
        {"values": item["embedding"]}
        for item in sorted(data.get("data") or [], key=lambda d: d.get("index", 0))
    ]
    result: dict = {"embeddings": vectors} if batch else {"embedding": vectors[0]}
    tokens = (data.get("usage") or {}).get("prompt_tokens")
    if tokens:
        result["usageMetadata"] = {"promptTokenCount": tokens}
    return result
