# SPDX-License-Identifier: Apache-2.0
"""YuE2 audio VAE decoder (Oobleck-style) in MLX.

Ported from the stable-audio-tools Oobleck decoder used by m-a-p/YuE2-Vae,
cross-checked against vpipe's Metal port (Apache-2.0). Reads the
``mlx-community/YuE2-Vae-fp32`` layout: weight-norm already folded and every
conv weight stored as ``(C_out, K, C_in)`` -- MLX's own conv layout, so the
tensors load as-is.

Latents ``[frames, 64]`` (25 per second) become 48 kHz stereo PCM, 1920
samples per latent frame, decoded in overlapping tiles so memory stays flat
in the song's length.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

_DILATIONS = (1, 3, 9)


@dataclass
class VaeConfig:
    latent_dim: int = 64
    channels: int = 64
    out_channels: int = 2
    c_mults: list[int] = field(default_factory=lambda: [1, 2, 4, 8, 16, 32])
    strides: list[int] = field(default_factory=lambda: [2, 2, 4, 4, 5, 6])
    final_tanh: bool = False
    sample_rate: int = 48000
    core_frames: int = 1024
    halo_frames: int = 16

    @property
    def hop(self) -> int:
        h = 1
        for s in self.strides:
            h *= s
        return h

    @classmethod
    def from_dir(cls, path: Path | str) -> VaeConfig:
        cfg = json.loads((Path(path) / "config.json").read_text())
        if cfg.get("model_type") != "yue2_vae":
            raise ValueError(f"{path} is not a YuE2 VAE (model_type != yue2_vae)")
        d = cfg.get("decoder_config", {})
        for bad in ("use_filter", "antialias_activation", "use_nearest_upsample"):
            if d.get(bad):
                raise ValueError(f"unsupported YuE2 VAE decoder option: {bad}")
        c = cls(
            latent_dim=d.get("latent_dim", 64),
            channels=d.get("channels", 64),
            out_channels=d.get("out_channels", 2),
            c_mults=list(d.get("c_mults", [1, 2, 4, 8, 16, 32])),
            strides=list(d.get("strides", [2, 2, 4, 4, 5, 6])),
            final_tanh=bool(d.get("final_tanh", False)),
            sample_rate=cfg.get("sample_rate", 48000),
            core_frames=cfg.get("decode_core_frames", 1024),
            halo_frames=cfg.get("decode_halo_frames", 16),
        )
        if len(c.c_mults) != len(c.strides):
            raise ValueError("decoder c_mults and strides disagree")
        return c


class SnakeBeta(nn.Module):
    """x + sin(e^a x)^2 / (e^b + 1e-9), parameters stored in log space."""

    def __init__(self, ch: int):
        super().__init__()
        self.alpha = mx.zeros((ch,))
        self.beta = mx.zeros((ch,))

    def __call__(self, x: mx.array) -> mx.array:
        a = mx.exp(self.alpha)
        rb = 1.0 / (mx.exp(self.beta) + 1e-9)
        return x + mx.square(mx.sin(a * x)) * rb


class _Seq(nn.Module):
    """``layers``-indexed container so checkpoint keys map directly."""

    def __init__(self, layers: list):
        super().__init__()
        self.layers = layers


class ResidualUnit(_Seq):
    def __init__(self, ch: int, dilation: int):
        super().__init__(
            [
                SnakeBeta(ch),
                nn.Conv1d(ch, ch, 7, padding=3 * dilation, dilation=dilation),
                SnakeBeta(ch),
                nn.Conv1d(ch, ch, 1),
            ]
        )

    def __call__(self, x: mx.array) -> mx.array:
        y = x
        for layer in self.layers:
            y = layer(y)
        return x + y


class DecoderBlock(_Seq):
    def __init__(self, cin: int, cout: int, stride: int):
        super().__init__(
            [
                SnakeBeta(cin),
                # Oobleck pads a transposed conv by ceil(stride / 2), not
                # (k - stride) / 2 -- they differ at stride 5.
                nn.ConvTranspose1d(
                    cin, cout, 2 * stride, stride=stride, padding=(stride + 1) // 2
                ),
                *[ResidualUnit(cout, d) for d in _DILATIONS],
            ]
        )

    def __call__(self, x: mx.array) -> mx.array:
        for layer in self.layers:
            x = layer(x)
        return x


class OobleckDecoder(_Seq):
    def __init__(self, c: VaeConfig):
        mults = [1] + list(c.c_mults)
        n = len(c.strides)
        layers: list = [nn.Conv1d(c.latent_dim, c.channels * mults[-1], 7, padding=3)]
        for i in range(n, 0, -1):
            layers.append(
                DecoderBlock(
                    c.channels * mults[i], c.channels * mults[i - 1], c.strides[i - 1]
                )
            )
        layers.append(SnakeBeta(c.channels))
        layers.append(nn.Conv1d(c.channels, c.out_channels, 7, padding=3, bias=False))
        super().__init__(layers)

    def __call__(self, x: mx.array) -> mx.array:
        for layer in self.layers:
            x = layer(x)
        return x


class YuE2Vae(nn.Module):
    def __init__(self, config: VaeConfig):
        super().__init__()
        self.config = config
        self.decoder = OobleckDecoder(config)

    @classmethod
    def from_dir(cls, path: Path | str, dtype: mx.Dtype = mx.float32) -> YuE2Vae:
        path = Path(path)
        vae = cls(VaeConfig.from_dir(path))
        weights = mx.load(str(path / "decoder.safetensors"))
        weights = {
            k: v.astype(dtype) if k.endswith(("weight", "bias")) else v
            for k, v in weights.items()
        }
        vae.load_weights(list(weights.items()), strict=True)
        mx.eval(vae.parameters())
        return vae

    def natural_length(self, frames: int) -> int:
        length = frames
        for s in reversed(self.config.strides):
            length = (length - 1) * s - 2 * ((s + 1) // 2) + 2 * s
        return length

    def decode_tile(self, z: mx.array) -> mx.array:
        """``z``: ``[T, latent_dim]`` -> ``[T', out_channels]`` float32."""
        dtype = self.decoder.layers[0].weight.dtype
        y = self.decoder(z[None].astype(dtype))[0].astype(mx.float32)
        return mx.tanh(y) if self.config.final_tanh else y

    def decode(
        self,
        latents: mx.array,
        *,
        clamp: bool = True,
        progress: Callable[[int, int], bool] | None = None,
    ) -> mx.array:
        """Decode ``[frames, latent_dim]`` latents to ``[samples, channels]``.

        Tiles of ``core_frames`` with ``halo_frames`` of context each side;
        only each tile's core is kept, so seams match a whole-song decode.
        ``progress(done, total)`` returning False cancels (raises).
        """
        c = self.config
        frames = int(latents.shape[0])
        if frames <= 0:
            raise ValueError("empty latent")
        # At least one halo frame: the stride-5 stage drops a sample at each edge.
        hop, core, halo = c.hop, max(c.core_frames, 1), max(c.halo_frames, 1)
        total = self.natural_length(frames)
        tiles = (frames + core - 1) // core
        pieces = []
        for ti in range(tiles):
            start = ti * core
            end = min(frames, start + core)
            left, right = max(0, start - halo), min(frames, end + halo)
            tile = self.decode_tile(latents[left:right])
            crop = (start - left) * hop
            out_len = min(end * hop, total) - start * hop
            if crop + out_len > tile.shape[0]:
                raise RuntimeError("a VAE tile did not cover its core")
            piece = tile[crop : crop + out_len]
            mx.eval(piece)
            pieces.append(piece)
            if progress is not None and progress(ti + 1, tiles) is False:
                raise InterruptedError("VAE decode cancelled")
        pcm = mx.concatenate(pieces, axis=0)
        return mx.clip(pcm, -1.0, 1.0) if clamp else pcm

    @staticmethod
    def weight_bytes(path: Path | str) -> int:
        f = Path(path) / "decoder.safetensors"
        return f.stat().st_size if f.exists() else 0
