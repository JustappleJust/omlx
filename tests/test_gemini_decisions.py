# SPDX-License-Identifier: Apache-2.0

import pytest
from pydantic import ValidationError

from omlx.api.gemini_decisions import (
    GeminiDecisionRequest,
    decision_response,
    to_systemone_request,
)


@pytest.fixture
def batch():
    return {
        "model": "local-model",
        "input": "The latest release causes every checkout to fail.",
        "questions": {
            "outage": {
                "type": "noul",
                "instructions": "Is there a production outage?",
                "criteria": {
                    "true_description": "Production is unavailable.",
                    "false_description": "Production is operating normally.",
                },
            },
            "team": {
                "type": "choice",
                "instructions": "Who should handle the issue?",
                "criteria": {"billing": "Payment disputes", "on-call": "Outages"},
            },
            "urgency": {
                "type": "score",
                "instructions": "How urgently must someone act?",
                "criteria": ["Routine", "Today", "Immediately"],
            },
        },
    }


def test_translate_keyed_questions(batch):
    request = to_systemone_request(
        GeminiDecisionRequest.model_validate({**batch, "model": "models/local-model"})
    )
    assert request.model == "local-model"
    assert request.state == "The latest release causes every checkout to fail."
    assert request.model_dump()["questions"] == {
        "outage": {
            "type": "noul",
            "instructions": "Is there a production outage?",
            "criteria": {
                "true": "Production is unavailable.",
                "false": "Production is operating normally.",
            },
        },
        "team": {
            "type": "choice",
            "instructions": "Who should handle the issue?",
            "criteria": {"billing": "Payment disputes", "on-call": "Outages"},
        },
        "urgency": {
            "type": "score",
            "instructions": "How urgently must someone act?",
            "criteria": ["Routine", "Today", "Immediately"],
        },
    }


def test_translate_single_and_mixed_input_blocks(batch):
    pixel = (
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO"
        "+X2S8AAAAASUVORK5CYII="
    )
    image = {"type": "image", "mime_type": "image/png", "data": pixel}
    single = to_systemone_request(
        GeminiDecisionRequest.model_validate({**batch, "input": image})
    )
    mixed = to_systemone_request(
        GeminiDecisionRequest.model_validate(
            {
                **batch,
                "input": [
                    {"type": "text", "text": "First"},
                    image,
                    {"type": "text", "text": "Then"},
                ],
            }
        )
    )
    assert (single.state, single.images) == ("", [f"data:image/png;base64,{pixel}"])
    assert (mixed.state, mixed.images) == (
        "First\n\nThen",
        [f"data:image/png;base64,{pixel}"],
    )


@pytest.mark.parametrize(
    "invalid",
    [
        [],
        {"type": "image", "mime_type": "image/png", "uri": "https://example.com/p.png"},
        {"type": "image", "mime_type": "image/png", "data": "not base64"},
        {"type": "image", "mime_type": "image/png", "data": "AA=="},
        {"type": "video", "mime_type": "video/mp4", "data": "AA=="},
    ],
)
def test_reject_unsupported_input(batch, invalid):
    with pytest.raises(ValidationError):
        GeminiDecisionRequest.model_validate({**batch, "input": invalid})


@pytest.mark.parametrize(
    "invalid",
    [
        {"type": "noul", "criteria": {"true": "Use only the Gemini field names"}},
        {"type": "choice", "criteria": {"on-call": 1}},
        {"type": "score", "criteria": {"0": "Routine", "1": "Immediately"}},
    ],
)
def test_reject_invalid_criteria(batch, invalid):
    question = {"instructions": "Decide", **invalid}
    with pytest.raises(ValidationError):
        GeminiDecisionRequest.model_validate({**batch, "questions": {"q": question}})


def test_serialize_observed_answers_and_usage(batch):
    request = GeminiDecisionRequest.model_validate(batch)
    result = {
        "model": "local-model",
        "answers": {
            "outage": {"type": "noul", "noul": 0.84},
            "team": {
                "type": "choice",
                "choice": "on-call",
                "probabilities": {"billing": 0.11, "on-call": 0.89},
                "confidence": 0.76,
            },
            "urgency": {
                "type": "score",
                "score": 1.8,
                "legend": {"0": "Routine", "1": "Today", "2": "Immediately"},
                "probabilities": {"0": 0.05, "1": 0.10, "2": 0.85},
                "confidence": 0.79,
            },
        },
        "usage": {"input_tokens": 117, "cached_tokens": 18, "output_tokens": 0},
    }
    assert decision_response(request, result) == {
        "answers": result["answers"],
        "usage": {
            "total_input_tokens": 117,
            "total_cached_tokens": 18,
            "total_output_tokens": 0,
            "total_tokens": 117,
        },
    }
