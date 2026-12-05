# SPDX-License-Identifier: Apache-2.0
"""YuE2-3B AR-NAR Mixture-of-Transformers backbone in MLX.

One checkpoint, two weight sets per layer:

* **AR** (``self_attn``, ``mlp``, ``input_/post_attention_layernorm``) -- a
  plain Qwen3 dense stack that writes the ABC score and the semantic codec
  tokens with an ordinary KV cache.
* **NAR** (``nar_self_attn``, ``nar_mlp``, ``nar_input_/nar_pre_mlp_layernorm``)
  -- the flow-matching velocity network. The AR weights prefill a chunk's
  tokens once; every velocity evaluation then runs the NAR weights over
  ``[START, latents..., END]`` attending that frozen K/V plus its own rows
  with no mask, positions continuing the AR sequence.

The reference's per-token mixing of the two sets is a training mechanism;
inference runs each pass with one set. Ported from m-a-p/YuE2
(multimodal-art-projection/YuE), cross-checked against vpipe's Metal port.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import KVCache
from mlx_lm.models.qwen3 import MLP, Attention
from mlx_lm.models.qwen3 import ModelArgs as Qwen3Args

from . import protocol as proto


@dataclass
class Yue2Config:
    hidden_size: int = 2048
    num_hidden_layers: int = 28
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int = 128
    intermediate_size: int = 6144
    vocab_size: int = proto.VOCAB
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1e6
    max_position_embeddings: int = proto.CONTEXT
    latent_dim: int = proto.LATENT_DIM
    max_latent_frames: int = 24576
    timestep_shift: float = 1.0
    generation: dict | None = None

    @classmethod
    def from_dir(cls, path: Path | str) -> Yue2Config:
        d = json.loads((Path(path) / "config.json").read_text())
        if d.get("model_type") != "yue2":
            raise ValueError(f"{path} is not a YuE2 checkpoint")
        if d.get("latent_type", "vae") != "vae":
            raise ValueError("only latent_type 'vae' is supported")
        kw = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        kw["generation"] = (d.get("mlx_yue2") or {}).get("generation")
        return cls(**kw)

    def qwen_args(self) -> Qwen3Args:
        return Qwen3Args(
            model_type="qwen3",
            hidden_size=self.hidden_size,
            num_hidden_layers=self.num_hidden_layers,
            intermediate_size=self.intermediate_size,
            num_attention_heads=self.num_attention_heads,
            rms_norm_eps=self.rms_norm_eps,
            vocab_size=self.vocab_size,
            num_key_value_heads=self.num_key_value_heads,
            max_position_embeddings=self.max_position_embeddings,
            head_dim=self.head_dim,
            tie_word_embeddings=False,
            rope_theta=self.rope_theta,
        )


class Yue2Layer(nn.Module):
    def __init__(self, a: Qwen3Args):
        super().__init__()
        self.self_attn = Attention(a)
        self.mlp = MLP(a.hidden_size, a.intermediate_size)
        self.input_layernorm = nn.RMSNorm(a.hidden_size, eps=a.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(a.hidden_size, eps=a.rms_norm_eps)
        self.nar_self_attn = Attention(a)
        self.nar_mlp = MLP(a.hidden_size, a.intermediate_size)
        self.nar_input_layernorm = nn.RMSNorm(a.hidden_size, eps=a.rms_norm_eps)
        self.nar_pre_mlp_layernorm = nn.RMSNorm(a.hidden_size, eps=a.rms_norm_eps)

    def ar(self, x: mx.array, mask, cache: KVCache) -> mx.array:
        h = x + self.self_attn(self.input_layernorm(x), mask, cache)
        return h + self.mlp(self.post_attention_layernorm(h))

    def nar(self, x: mx.array, ar_k: mx.array, ar_v: mx.array, offset: int) -> mx.array:
        at = self.nar_self_attn
        b, n, _ = x.shape
        h = self.nar_input_layernorm(x)
        q = at.q_norm(at.q_proj(h).reshape(b, n, at.n_heads, -1)).transpose(0, 2, 1, 3)
        k = at.k_norm(at.k_proj(h).reshape(b, n, at.n_kv_heads, -1)).transpose(
            0, 2, 1, 3
        )
        v = at.v_proj(h).reshape(b, n, at.n_kv_heads, -1).transpose(0, 2, 1, 3)
        q = at.rope(q, offset=offset)
        k = at.rope(k, offset=offset)
        keys = mx.concatenate([ar_k, k], axis=2)
        values = mx.concatenate([ar_v, v], axis=2)
        o = mx.fast.scaled_dot_product_attention(q, keys, values, scale=at.scale)
        o = o.transpose(0, 2, 1, 3).reshape(b, n, -1)
        x = x + at.o_proj(o)
        return x + self.nar_mlp(self.nar_pre_mlp_layernorm(x))


class _Backbone(nn.Module):
    def __init__(self, a: Qwen3Args):
        super().__init__()
        self.embed_tokens = nn.Embedding(a.vocab_size, a.hidden_size)
        self.layers = [Yue2Layer(a) for _ in range(a.num_hidden_layers)]
        self.norm = nn.RMSNorm(a.hidden_size, eps=a.rms_norm_eps)


class _TimeEmbedder(nn.Module):
    def __init__(self, hidden: int, freq_dim: int = 256):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = [nn.Linear(freq_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden)]

    def __call__(self, t: mx.array) -> mx.array:
        half = self.freq_dim // 2
        freqs = mx.exp(-math.log(10000.0) * mx.arange(half, dtype=mx.float32) / half)
        a = t.astype(mx.float32)[:, None] * freqs[None]
        dtype = self.mlp[0].weight.dtype
        e = mx.concatenate([mx.cos(a), mx.sin(a)], axis=-1).astype(dtype)
        for layer in self.mlp:
            e = layer(e)
        return e


class _PosEmbed(nn.Module):
    def __init__(self, n: int, hidden: int):
        super().__init__()
        self.pe = mx.zeros((n, hidden))


class Yue2Model(nn.Module):
    def __init__(self, config: Yue2Config):
        super().__init__()
        self.config = config
        a = config.qwen_args()
        self.args = a
        self.model = _Backbone(a)
        self.lm_head = nn.Linear(a.hidden_size, a.vocab_size, bias=False)
        self.vae2llm = nn.Linear(config.latent_dim, a.hidden_size)
        self.llm2vae = nn.Linear(a.hidden_size, config.latent_dim)
        self.time_embedder = _TimeEmbedder(a.hidden_size)
        self.latent_pos_embed = _PosEmbed(config.max_latent_frames, a.hidden_size)
        self._heads: dict[str, mx.array] = {}

    @classmethod
    def from_dir(cls, path: Path | str, quantize: str | None = None) -> Yue2Model:
        """``quantize``: None/"bf16", "ar8" (AR stack w8) or "int8" (AR+NAR w8)."""
        path = Path(path)
        m = cls(Yue2Config.from_dir(path))
        weights = {}
        for f in sorted(path.glob("model*.safetensors")):
            weights.update(mx.load(str(f)))
        m.load_weights(list(weights.items()), strict=True)
        del weights
        m._split_head()
        if quantize in ("ar8", "int8"):
            m._quantize(nar=quantize == "int8")
        mx.eval(m.parameters(), m._heads)
        return m

    def _split_head(self) -> None:
        # A phase only ever picks from its window; keep just those rows.
        w = self.lm_head.weight
        for phase in ("abc", "semantic"):
            win = proto.phase_window(phase)
            self._heads[phase] = mx.contiguous(w[win.row0 : win.row0 + win.rows])
        self.lm_head = None  # the full head is not needed past this point

    def _quantize(self, nar: bool) -> None:
        def pred(path: str, mod: nn.Module) -> bool:
            if not isinstance(mod, nn.Linear) or ".layers." not in f".{path}":
                return False
            is_nar = ".nar_" in f".{path}"
            return nar or not is_nar

        nn.quantize(self.model, group_size=64, bits=8, class_predicate=pred)

    def make_cache(self) -> list[KVCache]:
        return [KVCache() for _ in self.model.layers]

    def ar_hidden(self, ids: mx.array, cache: list[KVCache]) -> mx.array:
        """``ids``: ``[1, L]`` -> final-normed hidden ``[1, L, H]``."""
        x = self.model.embed_tokens(ids)
        mask = create_attention_mask(x, cache[0])
        for layer, c in zip(self.model.layers, cache):
            x = layer.ar(x, mask, c)
        return self.model.norm(x)

    def logits(self, ids: mx.array, cache: list[KVCache], phase: str) -> mx.array:
        """Window logits (float32) at the last position of ``ids``."""
        h = self.ar_hidden(ids, cache)[:, -1, :]
        return (h @ self._heads[phase].T).astype(mx.float32)[0]

    def prefill_kv(self, ids: list[int]) -> tuple[list[mx.array], list[mx.array]]:
        """AR-prefill a chunk's tokens; return each layer's K/V ``[1, KV, n, D]``."""
        cache = self.make_cache()
        x = self.model.embed_tokens(mx.array(ids)[None])
        mask = create_attention_mask(x, cache[0])
        for layer, c in zip(self.model.layers, cache):
            x = layer.ar(x, mask, c)
        ks = [c.keys[..., : c.offset, :] for c in cache]
        vs = [c.values[..., : c.offset, :] for c in cache]
        mx.eval(ks, vs)
        return ks, vs

    def velocity(
        self, state: mx.array, t: float, ks: list[mx.array], vs: list[mx.array]
    ) -> mx.array:
        """One flow-matching evaluation.

        ``state``: ``[frames, Z]`` bf16 ODE state; ``t`` the timestep in
        (0, 1] (1 = noise). Returns the latent rows' velocity ``[frames, Z]``.
        """
        dtype = self.vae2llm.weight.dtype
        frames, latent_dim = state.shape
        n = ks[0].shape[2]
        # [START, latents, END]: the borders carry zeros through vae2llm.
        border = mx.zeros((1, latent_dim), dtype=state.dtype)
        rows = mx.concatenate([border, state, border], axis=0)[None]
        x = self.vae2llm(rows.astype(dtype))
        x = x + self.time_embedder(self._timestep(t))[:, None, :]
        x = x + self.latent_pos_embed.pe[: frames + 2][None]
        for layer, k, v in zip(self.model.layers, ks, vs):
            x = layer.nar(x, k, v, offset=n)
        out = self.llm2vae(self.model.norm(x))[0]
        return out[1:-1]

    def _timestep(self, t: float) -> mx.array:
        # The reference passes logit(t), then takes its sigmoid (in bf16) and
        # applies the shift; round-trip through bf16 the same way.
        raw = max(-20.0, min(20.0, math.log(t / (1.0 - t)))) if t < 1.0 else 20.0
        ts = mx.sigmoid(mx.array([raw], dtype=mx.bfloat16))
        s = self.config.timestep_shift
        if s != 1.0:
            ts = (s * ts) / (1.0 + (s - 1.0) * ts)
        return ts

    @staticmethod
    def weight_bytes(path: Path | str, quantize: str | None = None) -> int:
        path = Path(path)
        total = sum(f.stat().st_size for f in path.glob("model*.safetensors"))
        if quantize not in ("ar8", "int8"):
            return total
        c = Yue2Config.from_dir(path)
        hidden, ffn, head = c.hidden_size, c.intermediate_size, c.head_dim
        qd, kvd = c.num_attention_heads * head, c.num_key_value_heads * head
        per_set = (
            hidden * qd * 2 + hidden * kvd * 2 + 3 * hidden * ffn
        ) * 2  # bf16 bytes
        sets = c.num_hidden_layers * (2 if quantize == "int8" else 1)
        saved = int(
            per_set * sets * (1 - (8 + 32 / 64) / 16)
        )  # w8 + fp16 scale/bias per 64
        return total - saved
