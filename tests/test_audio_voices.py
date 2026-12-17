# SPDX-License-Identifier: Apache-2.0
"""Tests for GET /v1/audio/voices — list built-in TTS speaker names.

Voice and reference support come from static model metadata, without loading
an engine.
"""

import json
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def voices_client(tmp_path):
    """TestClient for the audio router with a pool entry backed by tmp_path."""
    from fastapi import FastAPI

    from omlx.api.audio_routes import router

    app = FastAPI()
    app.include_router(router)

    model_dir = tmp_path / "model"
    model_dir.mkdir()

    pool = MagicMock()
    pool.get_entry = MagicMock(
        return_value=MagicMock(model_path=str(model_dir))
    )
    pool.get_engine.side_effect = AssertionError("Voice metadata must not load an engine")

    with (
        patch("omlx.api.audio_routes._get_engine_pool", return_value=pool),
        patch(
            "omlx.server.resolve_model_id",
            side_effect=lambda model: model,
        ),
        TestClient(app, raise_server_exceptions=False) as client,
    ):
        yield client, pool, model_dir


class TestVoicesEndpoint:
    def test_missing_model_param_returns_400(self, voices_client):
        client, _, _ = voices_client
        response = client.get("/v1/audio/voices")
        assert response.status_code == 400

    def test_unknown_model_returns_404(self, voices_client):
        client, pool, _ = voices_client
        pool.get_entry.return_value = None
        response = client.get("/v1/audio/voices", params={"model": "nope"})
        assert response.status_code == 404

    def test_kokoro_style_voices_dir(self, voices_client):
        """Voice names come from the voices/ dir, deduped across formats."""
        client, _, model_dir = voices_client
        voices_dir = model_dir / "voices"
        voices_dir.mkdir()
        # Kokoro repos ship each voice in both formats; stems must dedupe.
        for name in ("af_heart", "af_alloy", "zm_yunxi"):
            (voices_dir / f"{name}.safetensors").write_bytes(b"0")
            (voices_dir / f"{name}.pt").write_bytes(b"0")
        (voices_dir / "README.md").write_text("not a voice")

        response = client.get("/v1/audio/voices", params={"model": "kokoro"})

        assert response.status_code == 200
        assert response.json() == {
            "model": "kokoro",
            "voices": ["af_alloy", "af_heart", "zm_yunxi"],
            "capabilities": {
                "reference_audio": False,
                "speed": True,
                "instructions": True,
                "reference_instructions": True,
            },
        }

    def test_fish_drama3_reference_capabilities_through_alias(self, voices_client):
        client, pool, model_dir = voices_client
        model_id = "fish-audio-drama-3-4bit"
        pool.get_entry.side_effect = lambda model: (
            MagicMock(model_path=str(model_dir)) if model == model_id else None
        )
        (model_dir / "config.json").write_text(json.dumps({"model_type": "fish_drama3"}))

        with patch("omlx.server.resolve_model_id", return_value=model_id):
            response = client.get("/v1/audio/voices", params={"model": "reference-voice"})

        assert response.status_code == 200
        assert response.json() == {
            "model": model_id,
            "voices": [],
            "capabilities": {
                "reference_audio": True,
                "speed": False,
                "instructions": False,
                "reference_instructions": False,
                "max_reference_audio_bytes": 15 * 1024 * 1024,
            },
        }

    def test_customvoice_spk_id_from_config(self, voices_client):
        """Qwen3-TTS CustomVoice speakers come from talker_config.spk_id."""
        client, _, model_dir = voices_client
        (model_dir / "config.json").write_text(json.dumps({
            "model_type": "qwen3_tts",
            "tts_model_type": "custom_voice",
            "talker_config": {
                "spk_id": {"vivian": 0, "aiden": 1, "serena": 2},
            },
        }))

        response = client.get(
            "/v1/audio/voices", params={"model": "qwen3-tts-customvoice"}
        )

        assert response.status_code == 200
        assert response.json()["voices"] == ["aiden", "serena", "vivian"]
        assert response.json()["capabilities"]["reference_audio"] is False

    def test_qwen_base_requires_a_speech_tokenizer_encoder(self, voices_client):
        client, _, model_dir = voices_client
        (model_dir / "config.json").write_text(json.dumps({
            "model_type": "qwen3_tts", "tts_model_type": "base",
        }))
        params = {"model": "no-model-name-heuristics"}
        response = client.get("/v1/audio/voices", params=params).json()
        assert response["capabilities"]["reference_audio"] is False
        assert "max_reference_audio_bytes" not in response["capabilities"]

        tokenizer = model_dir / "speech_tokenizer"
        tokenizer.mkdir()
        (tokenizer / "config.json").write_text("null")
        response = client.get("/v1/audio/voices", params=params).json()
        assert response["capabilities"]["reference_audio"] is False

        (tokenizer / "config.json").write_text(json.dumps({
            "encoder_config": {"hidden_size": 512},
        }))
        capabilities = client.get("/v1/audio/voices", params=params).json()["capabilities"]
        assert capabilities["reference_audio"] is True
        assert capabilities["reference_instructions"] is False

    def test_ming3_lists_builtin_voices_and_omni_does_not(self, voices_client):
        """Ming-3.0 voices live in code; Ming Omni (patch 4) has none."""
        client, _, model_dir = voices_client
        config = model_dir / "config.json"
        ming = {
            "model_type": "dense",
            "architectures": ["BailingMMNativeForConditionalGeneration"],
            "ditar_config": {"patch_size": 1},
        }
        config.write_text(json.dumps(ming))
        voices = client.get("/v1/audio/voices", params={"model": "ming"}).json()
        assert voices["voices"][:3] == ["US_Emma", "UK_George", "UK_Charlotte"]
        assert "灵小柔" in voices["voices"]
        assert voices["capabilities"]["reference_audio"] is True

        config.write_text(json.dumps({**ming, "ditar_config": {"patch_size": 4}}))
        voices = client.get("/v1/audio/voices", params={"model": "ming"}).json()
        assert voices["voices"] == []
        assert voices["capabilities"]["reference_audio"] is False

    def test_ming3_tiny_accepts_reference_without_numeric_speed(self, voices_client):
        client, _, model_dir = voices_client
        (model_dir / "config.json").write_text(json.dumps({"model_type": "lingv3_tts"}))
        capabilities = client.get("/v1/audio/voices", params={"model": "tiny"}).json()["capabilities"]
        assert capabilities["reference_audio"] is True
        assert capabilities["speed"] is False
        assert capabilities["reference_instructions"] is False

    def test_model_without_named_voices_returns_empty_list(self, voices_client):
        """Voice-cloning base models legitimately have no named speakers."""
        client, _, model_dir = voices_client
        (model_dir / "config.json").write_text(json.dumps({
            "model_type": "vibevoice",
        }))

        response = client.get("/v1/audio/voices", params={"model": "vibevoice"})

        assert response.status_code == 200
        assert response.json()["voices"] == []

    @pytest.mark.parametrize("config", [None, "[]"])
    def test_no_usable_config_returns_empty_list(self, voices_client, config):
        client, _, model_dir = voices_client
        if config is not None:
            (model_dir / "config.json").write_text(config)
        response = client.get("/v1/audio/voices", params={"model": "bare"})
        assert response.status_code == 200
        assert response.json()["voices"] == []
        assert response.json()["capabilities"]["reference_audio"] is False

    def test_realtime_voices_differ_from_tts_voices(self, voices_client):
        """LFM3 voice chat has one fixed voice; Qwen3-Omni lists its speakers."""
        client, _, model_dir = voices_client
        config = model_dir / "config.json"
        config.write_text(json.dumps({"model_type": "lfm3_audio"}))
        tts = client.get("/v1/audio/voices", params={"model": "lfm3"})
        realtime = client.get(
            "/v1/audio/voices", params={"model": "lfm3", "realtime": "true"}
        )
        assert tts.json()["voices"] == ["female", "male"]
        assert realtime.json() == {
            "model": "lfm3",
            "voices": [],
            "instructions": "",
            "capabilities": {"input_image": False, "tools": True},
        }

        config.write_text(json.dumps({
            "model_type": "qwen3_omni_moe",
            "talker_config": {"speaker_id": {"chelsie": 2301, "ethan": 2302}},
        }))
        realtime = client.get(
            "/v1/audio/voices", params={"model": "omni", "realtime": "true"}
        )
        assert realtime.json()["voices"] == ["chelsie", "ethan"]
        assert realtime.json()["instructions"].startswith("You are Qwen-Omni")
        assert realtime.json()["capabilities"] == {"input_image": True, "tools": True}
