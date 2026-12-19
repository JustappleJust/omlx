# SPDX-License-Identifier: Apache-2.0
"""Music generation: adapters, protocol, VAE tiling, discovery and pool wiring."""

import base64
import io
import json
import wave
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from mlx.utils import tree_flatten
from mlx_audio.music.models.ace_music.conditions import Condition, format_condition

from omlx import server
from omlx.api import music_routes
from omlx.engine.audio_utils import audio_to_wav_bytes
from omlx.engine.music_gen import MusicGenEngine
from omlx.engine_pool import EnginePool
from omlx.model_discovery import _is_model_dir, detect_model_type, discover_models
from omlx.model_settings import ModelSettings
from omlx.music_gen.ace import AceMusicAdapter, _AceRuntime, _load_packed_lm
from omlx.music_gen.base import (
    MusicGenerationCancelledError,
    MusicGenParams,
    MusicOutput,
)
from omlx.music_gen.registry import (
    is_music_component_dir,
    is_music_model_dir,
    music_available,
)
from omlx.music_gen.yue2 import protocol as proto
from omlx.music_gen.yue2.adapter import find_vae_dir
from omlx.music_gen.yue2.vae import VaeConfig, YuE2Vae

GB = 1024**3


def _sparse(path: Path, size: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.truncate(size)


def make_yue2(root: Path, *, vae=True, tokenizer=True) -> Path:
    model = root / "mlx-community" / "YuE2-3B-bf16"
    model.mkdir(parents=True)
    (model / "config.json").write_text(
        json.dumps(
            {
                "model_type": "yue2",
                "architectures": ["YuE2ForCausalLM"],
                "latent_type": "vae",
                "hidden_size": 2048,
                "num_hidden_layers": 28,
                "num_attention_heads": 16,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "intermediate_size": 6144,
            }
        )
    )
    _sparse(model / "model.safetensors", 7 * GB)
    if tokenizer:
        (model / "qwen.tiktoken").write_text("")
    if vae:
        v = root / "mlx-community" / "YuE2-Vae-fp32"
        v.mkdir(parents=True)
        (v / "config.json").write_text(json.dumps({"model_type": "yue2_vae"}))
        _sparse(v / "decoder.safetensors", GB // 2)
    return model


# ---- protocol ---------------------------------------------------------------


def test_phase_windows():
    a = proto.phase_window("abc")
    assert (a.row0, a.rows, a.end) == (0, proto.ABC_END + 1, proto.ABC_END)
    m = proto.phase_window("semantic")
    assert (m.row0, m.end, m.row0 + m.rows) == (
        proto.MUSIC_END,
        proto.MUSIC_END,
        proto.CODEC_OFFSET + proto.CODEC_SIZE,
    )


def test_end_id_barred_before_min_tokens():
    s = proto.Sampling(temperature=0.0, min_tokens=2, repetition_penalty=1.0)
    lg = np.zeros(proto.phase_window("semantic").rows, np.float32)
    lg[0] = 9.0  # MUSIC_END
    lg[1 + 5] = 3.0
    p = proto.TokenPicker("semantic", s, 1)
    assert p.pick(lg, 0) == proto.CODEC_OFFSET + 5
    assert p.pick(lg, 2) == proto.MUSIC_END


def test_repetition_penalty_is_windowed():
    s = proto.Sampling(
        temperature=0.0, min_tokens=0, repetition_penalty=1.2, penalty_window=2
    )
    lg = np.zeros(proto.phase_window("semantic").rows, np.float32)
    lg[0] = -9.0
    lg[1 + 5] = 3.0
    lg[1 + 6] = 2.5
    q = proto.TokenPicker("semantic", s, 1)
    q.accept(proto.CODEC_OFFSET + 5)
    q.accept(proto.CODEC_OFFSET + 5)
    assert q.pick(lg, 0) == proto.CODEC_OFFSET + 6  # 3.0 / 1.2**2 < 2.5
    q.accept(proto.CODEC_OFFSET + 7)
    q.accept(proto.CODEC_OFFSET + 8)
    assert q.pick(lg, 0) == proto.CODEC_OFFSET + 5


def test_score_phase_never_picks_specials():
    s = proto.Sampling.abc_default()
    s.temperature, s.min_tokens = 0.0, 0
    la = np.zeros(proto.phase_window("abc").rows, np.float32)
    la[proto.EOD] = 50.0
    la[proto.ABC_START] = 40.0
    la[100] = 1.0
    assert proto.TokenPicker("abc", s, 1).pick(la, 0) == 100


def test_sampled_pick_stays_in_top_k_and_is_seeded():
    s = proto.Sampling(min_tokens=0, top_k=3)
    ls = np.full(proto.phase_window("semantic").rows, -5.0, np.float32)
    ls[1 + 10 : 1 + 14] = [4.0, 3.9, 3.8, 3.7]
    u1, u2 = proto.TokenPicker("semantic", s, 42), proto.TokenPicker("semantic", s, 42)
    picks = [u1.pick(ls, i) for i in range(64)]
    assert picks == [u2.pick(ls, i) for i in range(64)]
    assert set(picks) <= {
        proto.CODEC_OFFSET + 10,
        proto.CODEC_OFFSET + 11,
        proto.CODEC_OFFSET + 12,
    }


def test_cfg_rounds_after_every_op():
    c, u = np.array([1.234], np.float32), np.array([0.5], np.float32)
    d = proto._bf16(c - u)
    assert (
        proto.cfg_combine(c, u, 1.01)[0]
        == proto._bf16(u + proto._bf16(np.float32(1.01) * d))[0]
    )


def test_chunk_ranges_follow_the_reference_cut():
    assert proto.chunk_ranges(5000, 2000) == [(0, 5000)]
    r = proto.chunk_ranges(9000, 8000)
    assert len(r) == 2 and r[0] == (0, (24576 - 8003) // 2)


class _Tok:
    def encode(self, text):
        return [ord(ch) for ch in text]


def test_prefixes():
    tok = _Tok()
    r = proto.Request(style="pop", lyrics="[Verse]\nla", cot="full")
    text = [proto.EOD] + tok.encode(
        "Generate a chord-annotated ABC transcription, then generate music with codec tokens "
        "from the given conditions.\n[Tags]\npop\n[Lyrics]\n[Verse]\nla\n"
    )
    assert proto.token_prefix(r, tok) == text + [proto.ABC_START]
    assert proto.token_prefix(r, tok, [7, 8]) == text + [
        proto.ABC_START,
        7,
        8,
        proto.ABC_END,
        proto.MUSIC_START,
    ]
    off = proto.Request(style="pop", lyrics="la", cot="off")
    assert proto.token_prefix(off, tok)[-3:] == [
        proto.ABC_START,
        proto.ABC_END,
        proto.MUSIC_START,
    ]
    assert proto.negative_prefix(off, tok)[-1] == proto.MUSIC_START
    assert off.guidance() == pytest.approx(1.01) and r.guidance() == 1.0


def test_request_rejects_score_without_planning():
    with pytest.raises(ValueError):
        proto.Request(style="pop", abc="X:1", cot="off").validate()


# ---- VAE ----------------------------------------------------------------------


def _tiny_vae() -> YuE2Vae:
    cfg = VaeConfig(
        latent_dim=4,
        channels=2,
        c_mults=[1, 2],
        strides=[2, 5],
        core_frames=8,
        halo_frames=16,
    )
    vae = YuE2Vae(cfg)
    mx.random.seed(0)
    vae.load_weights(
        [
            (k, mx.random.normal(v.shape) * 0.3)
            for k, v in tree_flatten(vae.parameters())
        ]
    )
    return vae


def test_vae_tiled_decode_matches_whole_decode():
    vae = _tiny_vae()
    z = mx.random.normal((30, 4))
    whole = vae.decode_tile(z)
    tiled = vae.decode(z, clamp=False)
    assert tiled.shape == whole.shape == (vae.natural_length(30), 2)
    assert mx.allclose(tiled, whole, atol=1e-5).item()


# ---- discovery and pool -----------------------------------------------------


def test_discovered_as_music_model_and_vae_hidden(tmp_path):
    model = make_yue2(tmp_path)
    vae = tmp_path / "mlx-community" / "YuE2-Vae-fp32"
    assert is_music_model_dir(model) and detect_model_type(model) == "audio_music"
    assert is_music_component_dir(vae) and not _is_model_dir(vae)
    assert find_vae_dir(model) == vae
    found = discover_models(tmp_path)
    assert set(found) == {"YuE2-3B-bf16"}
    assert found["YuE2-3B-bf16"].engine_type == "audio_music"


@pytest.mark.parametrize("missing", ["vae", "tokenizer"])
def test_incomplete_music_model_is_skipped(tmp_path, missing):
    make_yue2(tmp_path, **{missing: False})
    assert discover_models(tmp_path) == {}


@pytest.mark.parametrize("config", ["null", "[]"])
def test_non_object_config_is_not_a_music_model(tmp_path, config):
    (tmp_path / "config.json").write_text(config)
    assert not is_music_model_dir(tmp_path)
    assert not is_music_component_dir(tmp_path)


def test_hf_cache_snapshot_finds_vae_in_another_repo(tmp_path):
    hub = tmp_path / "hub"
    model = hub / "models--mlx-community--YuE2-3B-bf16" / "snapshots" / "a"
    vae = hub / "models--mlx-community--YuE2-Vae-fp32" / "snapshots" / "b"
    for d in (model, vae):
        d.mkdir(parents=True)
    (vae / "config.json").write_text(json.dumps({"model_type": "yue2_vae"}))
    (vae / "decoder.safetensors").write_bytes(b"")
    assert find_vae_dir(model) == vae


def test_pool_builds_music_engine_and_resizes_for_quantization(tmp_path):
    make_yue2(tmp_path)
    pool = EnginePool()
    pool._get_final_ceiling = lambda: 0
    pool.discover_models(str(tmp_path))
    entry = pool.get_entry("YuE2-3B-bf16")
    assert entry.model_type == entry.engine_type == "audio_music"
    bf16 = entry.estimated_size
    pool.refresh_music_estimate(entry, ModelSettings(music_quantize="int8"))
    assert entry.estimated_size < bf16
    assert pool._music_quantize_setting(entry, None) == "bf16"
    assert pool._music_quantize_setting(entry, "ar8") == "ar8"
    a = pool._engine_runtime_signature(
        "YuE2-3B-bf16", ModelSettings(music_quantize="ar8")
    )
    b = pool._engine_runtime_signature(
        "YuE2-3B-bf16", ModelSettings(music_quantize="int8")
    )
    assert a != b


def test_engine_rejects_unknown_quantization():
    with pytest.raises(ValueError):
        MusicGenEngine("x", quantize="int4")


def test_ace_availability_does_not_depend_on_tiktoken(tmp_path, monkeypatch):
    ace = tmp_path / "ACE"
    ace.mkdir()
    (ace / "config.json").write_text(json.dumps({"model": "ace-music-v1-flash"}))
    yue2 = make_yue2(tmp_path)
    monkeypatch.setattr(
        "omlx.music_gen.registry.importlib.util.find_spec", lambda _: None
    )
    assert music_available()
    assert music_available(ace)
    assert not music_available(yue2)


class _TinyPackedLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(64, 4, bias=False)


def test_ace_dit_infers_vocal_language_when_plan_omits_it():
    lyrics = "[Chorus]\nWe will find our way home when the morning comes."
    _, lyric_prompt = format_condition(Condition("Folk pop", lyrics, 30))

    assert lyric_prompt == f"# Languages\nen\n\n# Lyric\n{lyrics}<|endoftext|>\n"


def test_ace_loader_strictly_loads_packed_affine_weights(tmp_path):
    config = {"quantization": {"bits": 8, "mode": "affine", "group_size": 64}}
    source = _TinyPackedLM()
    nn.quantize(source, **config["quantization"])
    path = tmp_path / "model.safetensors"
    mx.save_safetensors(str(path), dict(tree_flatten(source.parameters())))
    weights = mx.load(str(path))

    model = _TinyPackedLM()
    _load_packed_lm(model, weights, config)
    assert model.proj.weight.dtype == mx.uint32
    assert model.proj.weight.shape == (4, 16)
    for param in ("weight", "scales", "biases"):
        assert mx.array_equal(model.proj[param], weights[f"proj.{param}"]).item()
    inputs = mx.arange(64, dtype=mx.float32)[None]
    assert mx.array_equal(model.proj(inputs), source.proj(inputs)).item()

    missing_biases = {k: v for k, v in weights.items() if k != "proj.biases"}
    with pytest.raises(ValueError, match=r"proj\.biases"):
        _load_packed_lm(_TinyPackedLM(), missing_biases, config)


class _AceChunks:
    def __init__(self):
        self.closed = 0
        self.calls = []

    def generate(self, prompt, *, progress_callback, **kwargs):
        self.calls.append((prompt, kwargs))
        try:
            progress_callback("plan", 1, 1024)
            progress_callback("music", 25, 50)
            yield SimpleNamespace(
                audio=np.full((2, 2), 0.25),
                sample_rate=48000,
                prompt={"score": "draft", "music_tokens": [1]},
                processing_time_seconds=1.0,
            )
            progress_callback("denoise", 25, 50)
            progress_callback("decode", 50, 50)
            yield SimpleNamespace(
                audio=np.full((3, 2), -0.25),
                sample_rate=48000,
                prompt={"score": "X:1\nK:C\nC|", "music_tokens": [1, 2, 3]},
                processing_time_seconds=2.0,
            )
        finally:
            self.closed += 1


def test_ace_generate_joins_pcm_and_uses_final_metadata():
    adapter = AceMusicAdapter()
    backend = _AceChunks()
    stages = []
    params = MusicGenParams(style="soft guitar", cot="melody", seed=42)
    out = adapter.generate(
        _AceRuntime(backend), params, lambda *args: stages.append(args)
    )

    assert backend.calls == [
        (
            "soft guitar",
            {
                "lyrics": "",
                "score": None,
                "generate_score": False,
                "duration": 30.0,
                "steps": 15,
                "cfg_scale": 1.0,
                "seed": 42,
            },
        )
    ]
    assert stages == [
        ("score", 1, 1024),
        ("song", 25, 50),
        ("latents", 25, 50),
        ("decode", 50, 50),
    ]
    assert out.score == "X:1\nK:C\nC|"
    assert out.tokens == {"song": 3}
    assert out.timings == {"total_s": 2.0}
    assert out.audio.dtype == np.float32
    with wave.open(io.BytesIO(audio_to_wav_bytes(out.audio, out.sample_rate))) as wav:
        assert (wav.getnchannels(), wav.getframerate(), wav.getnframes()) == (
            2,
            48000,
            5,
        )
        np.testing.assert_array_equal(
            np.frombuffer(wav.readframes(5), dtype="<i2"),
            [8191] * 4 + [-8191] * 6,
        )


def test_ace_cancel_closes_iterator_and_can_generate_again():
    adapter = AceMusicAdapter()
    backend = _AceChunks()
    runtime = _AceRuntime(backend)
    params = MusicGenParams(style="soft guitar", cot="full")

    def cancel_during_denoise(stage, done, total):
        if stage == "latents":
            adapter.cancel(runtime)

    with pytest.raises(MusicGenerationCancelledError):
        adapter.generate(runtime, params, cancel_during_denoise)
    assert backend.closed == 1
    assert adapter.generate(runtime, params, lambda *_: None).audio.shape == (5, 2)
    assert backend.calls[-1][1]["generate_score"] is True
    assert backend.closed == 2


@pytest.mark.parametrize(
    "overrides, error",
    [
        ({"cot": "off"}, "supports cot"),
        ({"max_seconds": 0.5}, "duration"),
        ({"seed": 2**32}, "unsigned 32-bit"),
        ({"cfg_scale": 0.0}, "positive"),
    ],
)
def test_ace_validates_backend_limits(overrides, error):
    args = {"style": "guitar", "cot": "melody", **overrides}
    with pytest.raises(ValueError, match=error):
        AceMusicAdapter().validate_params(MusicGenParams(**args))


@pytest.mark.parametrize("family, default_cot", [("ace", "melody"), ("yue2", "full")])
def test_music_route_applies_model_planning_default_to_sse(
    tmp_path, monkeypatch, family, default_cot
):
    if family == "ace":
        model_path = tmp_path
        (model_path / "config.json").write_text('{"model":"ace-music-v1-flash"}')
    else:
        model_path = make_yue2(tmp_path)
    entry = SimpleNamespace(engine_type="audio_music", model_path=str(model_path))
    lease = []

    async def release_engine(model_id):
        lease.remove(model_id)

    async def generate(params, request_id, on_progress):
        assert params.cot == default_cot
        on_progress("decode", 1, 1)
        audio = np.array([[0.5, -0.5], [0.0, 0.25], [0.125, 0.0]])
        return MusicOutput(audio, 48000, "", {}, {"song": 1})

    async def get_engine(model, engine_type, *, _lease, _leased_out):
        lease.append(model)
        _leased_out.append(model)
        return SimpleNamespace(generate=generate)

    monkeypatch.setattr(music_routes, "_resolve_music_entry", lambda _: entry)
    monkeypatch.setattr(music_routes, "music_available", lambda _: True)
    monkeypatch.setattr(music_routes, "_record", lambda _: None)
    monkeypatch.setattr(server, "get_engine", get_engine)
    monkeypatch.setattr(
        server,
        "get_engine_pool",
        lambda: SimpleNamespace(release_engine=release_engine),
    )
    app = FastAPI()
    app.include_router(music_routes.router)
    request = {"model": family, "style": "guitar", "seed": 42, "stream": True}
    with TestClient(app) as client:
        response = client.post("/v1/audio/music", json=request)
    assert response.status_code == 200
    assert not lease
    assert (
        'event: progress\ndata: {"stage": "decode", "done": 1, "total": 1}'
        in response.text
    )
    result = json.loads(response.text.split("event: result\ndata: ", 1)[1])
    assert (result["model"], result["seed"], result["tokens"]) == (
        family,
        42,
        {"song": 1},
    )
    with wave.open(io.BytesIO(base64.b64decode(result["audio"])), "rb") as wav:
        assert (wav.getnchannels(), wav.getframerate(), wav.getnframes()) == (
            2,
            48000,
            3,
        )
