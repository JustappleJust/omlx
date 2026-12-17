# SPDX-License-Identifier: Apache-2.0
"""Gemini Decisions request and response translation for System One."""

from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .gemini_models import InlineData
from .systemone_models import SystemOneQuestion, SystemOneRequest

_NonEmptyString = Annotated[str, Field(min_length=1)]


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class _TextInput(_StrictModel):
    type: Literal["text"]
    text: str


class _ImageInput(_StrictModel):
    type: Literal["image"]
    mime_type: Literal[
        "image/png", "image/jpeg", "image/webp", "image/gif", "image/bmp", "image/tiff"
    ]
    data: _NonEmptyString

    @property
    def data_uri(self) -> str:
        return f"data:{self.mime_type};base64,{self.data}"

    @model_validator(mode="after")
    def _inline_data(self) -> Self:
        InlineData.model_validate({"mimeType": self.mime_type, "data": self.data})
        return self


_InputPart = Annotated[_TextInput | _ImageInput, Field(discriminator="type")]


class _Question(_StrictModel):
    instructions: _NonEmptyString


class _NoulCriteria(_StrictModel):
    true: _NonEmptyString | None = Field(default=None, alias="true_description")
    false: _NonEmptyString | None = Field(default=None, alias="false_description")


class _NoulQuestion(_Question):
    type: Literal["noul"]
    criteria: _NoulCriteria | None = None


class _ChoiceQuestion(_Question):
    type: Literal["choice"]
    criteria: dict[_NonEmptyString, str] = Field(min_length=1)


class _ScoreQuestion(_Question):
    type: Literal["score"]
    criteria: list[_NonEmptyString] = Field(min_length=2)


_QuestionType = Annotated[
    _NoulQuestion | _ChoiceQuestion | _ScoreQuestion, Field(discriminator="type")
]


class GeminiDecisionRequest(_StrictModel):
    """Request for ``POST /v1beta/decisions``."""

    model: _NonEmptyString
    input: str | _InputPart | Annotated[list[_InputPart], Field(min_length=1)]
    questions: dict[_NonEmptyString, _QuestionType] = Field(min_length=1)


def to_systemone_request(request: GeminiDecisionRequest) -> SystemOneRequest:
    """Translate shared input and keyed questions to the local model contract."""
    images = []
    if isinstance(request.input, str):
        state = request.input
    else:
        parts = request.input if isinstance(request.input, list) else [request.input]
        texts = []
        for part in parts:
            if isinstance(part, _ImageInput):
                images.append(part.data_uri)
            else:
                texts.append(part.text)
        state = "\n\n".join(texts)
    return SystemOneRequest(
        model=request.model.removeprefix("models/"),
        state=state,
        images=images or None,
        questions={
            key: SystemOneQuestion(**question.model_dump(exclude_none=True))
            for key, question in request.questions.items()
        },
    )


_ANSWER_FIELDS = {
    "noul": ("noul", "confidence"),
    "choice": ("choice", "probabilities", "confidence"),
    "score": ("score", "legend", "probabilities", "confidence"),
}


def decision_response(request: GeminiDecisionRequest, result: dict) -> dict:
    """Serialize the answers and token counts reported by System One."""
    answers = {}
    for key, question in request.questions.items():
        answer = result["answers"][key]
        answers[key] = {"type": answer["type"]}
        for field in _ANSWER_FIELDS[question.type]:
            if field in answer and answer[field] is not None:
                answers[key][field] = answer[field]
    usage = result["usage"]
    input_tokens, output_tokens = usage["input_tokens"], usage["output_tokens"]
    total_usage = {
        "total_input_tokens": input_tokens,
        "total_output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }
    if "cached_tokens" in usage:
        total_usage["total_cached_tokens"] = usage["cached_tokens"]
    return {"answers": answers, "usage": total_usage}
