# Gemini Developer API compatibility

Use Gemini REST clients and the Google Gen AI SDK with locally served oMLX
models through `/v1beta`. This is a stateless subset of the Gemini Developer
API, not a connection to Google or a way to run Google's hosted models. The
existing `/v1` APIs are unchanged.

## Connect to oMLX

For a server listening at `http://127.0.0.1:8000`, the REST prefix is
`http://127.0.0.1:8000/v1beta`. When the server requires authentication, send
its inference API key (main or sub-key) in the `x-goog-api-key` header. Use
header authentication rather than a URL query parameter, which clients or
proxies may log even though oMLX redacts it in its HTTP access logs. Use the
oMLX key, not a Google credential.

```sh
curl -sS http://127.0.0.1:8000/v1beta/models \
  -H "x-goog-api-key: $OMLX_API_KEY"
```

Choose a local model by its `name`, such as `models/org/model`. In the examples
below, set `MODEL_ID` to the part after `models/` (`org/model` in this example).
Check `supportedGenerationMethods` to choose a model for your request. For
paginated lists, pass `nextPageToken` back as `pageToken` until the response
omits it.

```sh
curl -sS "http://127.0.0.1:8000/v1beta/models/${MODEL_ID}:generateContent" \
  -H "x-goog-api-key: $OMLX_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"contents":[{"role":"user","parts":[{"text":"Explain tides in one sentence."}]}]}'
```

For server-sent events (SSE), change the method suffix to
`:streamGenerateContent?alt=sse` and add `-N` to `curl`. Without `alt=sse`, the
stream is a JSON array. Neither stream sends an OpenAI `[DONE]` marker.

### Google Gen AI SDK (Python)

Install `google-genai` in the client environment; the oMLX server does not
need it. Pass the server origin as `base_url` and `v1beta` as `api_version`
so the SDK appends the prefix once. Use the Gemini Developer API, not Vertex AI.

```python
import os

from google import genai
from google.genai import types

with genai.Client(
    vertexai=False,
    api_key=os.environ["OMLX_API_KEY"],
    http_options=types.HttpOptions(
        base_url="http://127.0.0.1:8000",
        api_version="v1beta",
    ),
) as client:
    for model in client.models.list():
        print(model.name, model.supported_actions)

    for chunk in client.models.generate_content_stream(
        model=os.environ["MODEL_ID"],
        contents="Explain tides in one sentence.",
    ):
        if chunk.text:
            print(chunk.text, end="", flush=True)
```

## Supported endpoints

Paths below are relative to `/v1beta`.

| Endpoint | What oMLX supports | Requirements and limits |
| --- | --- | --- |
| `GET /models`, `GET /models/{model}` | The local visible model catalog and known metadata, with stateless `pageSize` / `pageToken` pagination for lists. | Uses local model names, including IDs with `/`. This is not a list of Google models. |
| `POST /models/{model}:generateContent`, `:streamGenerateContent` | One text candidate; text system instructions, supported sampling settings, JSON or JSON Schema output, and client-side function calling. | Inline image and WAV/FLAC inputs, function calling, and constrained output depend on the local model and backend. Unsupported capabilities are rejected rather than simulated. |
| `POST /models/{model}:countTokens` | Counts the prepared prompt from `contents` or `generateContentRequest`, without running generation. | Requires a backend that can reliably count the supplied input. |
| `POST /models/{model}:embedContent`, `:batchEmbedContents` | One vector per `Content`; batch responses keep request order. `outputDimensionality` truncates vectors to the requested length up to the model's native dimension. | Use a local embedding model. Inline media requires a compatible embedding model; task-specific embeddings, OCR, and audio track extraction are not provided by this API. |
| `POST /interactions` | Foreground execution with a local `model`, synchronous JSON or SSE (`stream: true`). Responses use `steps`; streaming events include `event_type`. | Only stateless requests. Send the full conversation or steps on each turn, including any tool results. |
| `POST /decisions` | `noul` (probability of true), `choice`, and `score` questions keyed by client IDs. | Requires a local decision head or a chat model that supports option-logit scoring. Supported input and available probabilities or confidence depend on that backend; these are not calibrated Google scores. |

For example, count tokens with `{"contents":[{"parts":[{"text":"Hello"}]}]}`
and embed the same text with `{"content":{"parts":[{"text":"Hello"}]}}`,
using the appropriate model ID and method suffix for each request.

## Stateless interactions

Omitting `store` is equivalent to `store: false`. Response IDs identify the
current execution only; they cannot be used to retrieve, cancel, delete, or
resume an interaction. `store: true`, `previous_interaction_id`, continuation,
background execution, and agent requests are not supported.

```sh
curl -sS http://127.0.0.1:8000/v1beta/interactions \
  -H "x-goog-api-key: $OMLX_API_KEY" \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"${MODEL_ID}\",\"input\":\"Explain tides in one sentence.\",\"store\":false}"
```

## Outside the compatibility subset

There are no Gemini Files, CachedContents, Agents, background Batch jobs,
Webhooks, Voices, or Live API endpoints. There is no persistent voice creation
or server-side session history. The embedding batch method above runs in the
request; it does not create a background job. Internal inference caching is
unaffected and does not create a client-accessible resource.

Cloud safety controls and grounding, hosted tools, imported Files URIs, video inputs,
non-text generation, forced tool choice, and multiple candidates are not
supported. For function calling, the client runs the function and passes its
result back in a new request.

HTTP errors under `/v1beta` use `{"error":{"code":400,"message":"…","status":"INVALID_ARGUMENT"}}`.
