# SPDX-License-Identifier: Apache-2.0
"""Music generation (YuE2): protocol, VAE tiling, discovery and pool wiring."""

import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten

from omlx.engine.music_gen import MusicGenEngine
from omlx.engine_pool import EnginePool
from omlx.model_discovery import _is_model_dir, detect_model_type, discover_models
from omlx.model_settings import ModelSettings
from omlx.music_gen.registry import is_music_component_dir, is_music_model_dir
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
    assert pool._music_quantize_setting(None) == "bf16"
    assert pool._music_quantize_setting(ModelSettings(music_quantize="ar8")) == "ar8"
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
