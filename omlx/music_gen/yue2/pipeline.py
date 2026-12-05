# SPDX-License-Identifier: Apache-2.0
"""YuE2 song generation: score -> semantic tokens -> latents -> PCM."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import mlx.core as mx
import numpy as np

from . import protocol as proto
from .model import Yue2Model
from .vae import YuE2Vae

logger = logging.getLogger(__name__)

# progress(stage, done, total) -- stage in {"score", "song", "latents", "decode"}.
ProgressFn = Callable[[str, int, int], None]


class GenerationCancelledError(Exception):
    pass


@dataclass
class MusicParams:
    style: str = ""
    lyrics: str = ""
    score: str = ""
    cot: str = "full"
    seed: int = 831001
    cfg_scale: float = -1.0
    max_seconds: float = 0.0  # 0 => the model decides (capped by context)
    ode_steps: int = 32


@dataclass
class MusicResult:
    audio: np.ndarray  # [samples, channels] float32 in [-1, 1]
    sample_rate: int
    score: str
    seconds: float
    timings: dict = field(default_factory=dict)
    tokens: dict = field(default_factory=dict)


class Yue2Pipeline:
    def __init__(
        self, model_dir: Path | str, vae_dir: Path | str, quantize: str | None = None
    ):
        model_dir, vae_dir = Path(model_dir), Path(vae_dir)
        self.model_dir, self.vae_dir = model_dir, vae_dir
        self.tokenizer = proto.Yue2Tokenizer(model_dir / "qwen.tiktoken")
        self.model = Yue2Model.from_dir(model_dir, quantize=quantize)
        self.vae = YuE2Vae.from_dir(vae_dir)
        gen = self.model.config.generation or {}
        self.abc_default = proto.Sampling.from_config(
            proto.Sampling.abc_default(), gen.get("abc")
        )
        self.sem_default = proto.Sampling.from_config(
            proto.Sampling.semantic_default(), gen.get("semantic")
        )
        self.default_ode_steps = int(gen.get("ode_steps", 32))
        self.sample_rate = self.vae.config.sample_rate
        self._cancel = threading.Event()

    def cancel(self) -> None:
        self._cancel.set()

    def _check(self) -> None:
        if self._cancel.is_set():
            raise GenerationCancelledError()

    def _decode(
        self,
        prefix: list[int],
        phase: str,
        s: proto.Sampling,
        seed: int,
        negative: list[int] | None,
        cfg: float,
        legacy: bool,
        on_token: Callable[[int], None],
    ) -> tuple[list[int], bool]:
        s.validate()
        guided = cfg != 1.0 and negative
        picker = proto.TokenPicker(phase, s, seed, legacy)
        win = picker.window
        cc = self.model.make_cache()
        uc = self.model.make_cache() if guided else None

        def logits(ids: list[int], cache) -> mx.array:
            return self.model.logits(mx.array(ids)[None], cache, phase)

        cond = logits(prefix, cc)
        uncond = logits(negative, uc) if guided else None
        ids: list[int] = []
        eos = False
        for k in range(s.max_tokens):
            self._check()
            if guided:
                mx.eval(cond, uncond)
                lg = proto.cfg_combine(np.array(cond), np.array(uncond), cfg)
            else:
                lg = np.array(cond)
            tid = picker.pick(lg, k)
            if tid == win.end:
                eos = True
                break
            picker.accept(tid)
            ids.append(tid)
            on_token(k + 1)
            if k + 1 >= s.max_tokens:
                break
            cond = logits([tid], cc)
            if guided:
                uncond = logits([tid], uc)
            mx.async_eval(*((cond, uncond) if guided else (cond,)))
        del cc, uc
        return ids, not eos

    def generate(
        self, p: MusicParams, progress: ProgressFn | None = None
    ) -> MusicResult:
        self._cancel.clear()
        prog = progress or (lambda stage, done, total: None)
        req = proto.Request(
            style=p.style,
            lyrics=p.lyrics,
            abc=p.score,
            cot=p.cot,
            seed=int(p.seed),
            cfg_scale=float(p.cfg_scale),
        )
        req.validate()
        ctx = self.model.config.max_position_embeddings
        timings: dict = {}

        def clamp(s: proto.Sampling, prefix_len: int) -> None:
            s.max_tokens = max(1, min(s.max_tokens, ctx - prefix_len))
            s.min_tokens = min(s.min_tokens, s.max_tokens)

        abc_ids: list[int] | None = None
        score = p.score
        if req.cot != "off":
            if p.score:
                abc_ids = self.tokenizer.encode(proto.nfc(p.score))
            else:
                t0 = time.perf_counter()
                pre = proto.token_prefix(req, self.tokenizer)
                s = proto.Sampling(**vars(self.abc_default))
                clamp(s, len(pre))
                abc_ids, trunc = self._decode(
                    pre,
                    "abc",
                    s,
                    req.seed,
                    None,
                    1.0,
                    False,
                    lambda n: prog("score", n, s.max_tokens),
                )
                score = self.tokenizer.decode(abc_ids)
                timings["score_s"] = time.perf_counter() - t0
                logger.info(
                    "YuE2 score planned: %d tokens in %.1fs%s",
                    len(abc_ids),
                    timings["score_s"],
                    " (truncated)" if trunc else "",
                )

        t0 = time.perf_counter()
        planned = abc_ids if req.cot != "off" else None
        prefix = proto.token_prefix(req, self.tokenizer, planned)
        guide = req.guidance()
        negative = (
            proto.negative_prefix(req, self.tokenizer, planned)
            if guide != 1.0
            else None
        )
        ss = proto.Sampling(**vars(self.sem_default))
        if p.max_seconds and p.max_seconds > 0:
            ss.max_tokens = max(
                1,
                min(
                    ss.max_tokens,
                    int(np.ceil(p.max_seconds * proto.LATENTS_PER_SECOND)),
                ),
            )
        clamp(ss, max(len(prefix), len(negative or [])))
        song_ids, trunc = self._decode(
            prefix,
            "semantic",
            ss,
            req.seed,
            negative,
            guide,
            req.cot == "off",
            lambda n: prog("song", n, ss.max_tokens),
        )
        codes = [i - proto.CODEC_OFFSET for i in song_ids]
        timings["song_s"] = time.perf_counter() - t0
        if not codes:
            raise RuntimeError("the model ended the song before its first frame")
        logger.info(
            "YuE2 song written: %d tokens (%.1fs audio) in %.1fs%s",
            len(codes),
            len(codes) / proto.LATENTS_PER_SECOND,
            timings["song_s"],
            " (truncated)" if trunc else "",
        )

        t0 = time.perf_counter()
        steps = int(p.ode_steps or self.default_ode_steps)
        latents = self.synthesize(prefix, codes, req.seed, steps, prog)
        timings["latents_s"] = time.perf_counter() - t0

        t0 = time.perf_counter()

        def vae_prog(done: int, total: int) -> bool:
            prog("decode", done, total)
            return not self._cancel.is_set()

        try:
            pcm = self.vae.decode(latents, progress=vae_prog)
        except InterruptedError as e:
            raise GenerationCancelledError() from e
        audio = np.array(pcm, dtype=np.float32)
        timings["decode_s"] = time.perf_counter() - t0
        return MusicResult(
            audio=audio,
            sample_rate=self.sample_rate,
            score=score,
            seconds=audio.shape[0] / self.sample_rate,
            timings=timings,
            tokens={
                "score": len(abc_ids or []),
                "song": len(codes),
                "truncated": trunc,
            },
        )

    def synthesize(
        self,
        prefix: list[int],
        codes: list[int],
        seed: int,
        steps: int,
        prog: ProgressFn,
    ) -> mx.array:
        """Flow matching per context chunk, midpoint ODE from t=1 to t=0."""
        latent_dim = self.model.config.latent_dim
        frames = len(codes)
        ranges = proto.chunk_ranges(
            frames, len(prefix), self.model.config.max_position_embeddings
        )
        if not ranges:
            raise RuntimeError("the prefix leaves no acoustic context")
        # The whole song's noise is drawn once and cut at the chunk borders.
        noise = mx.random.normal((frames, latent_dim), key=mx.random.key(seed)).astype(
            mx.bfloat16
        )
        total = len(ranges) * steps * 2
        done = 0
        dt = 1.0 / steps
        out = []
        for a, b in ranges:
            ar = (
                prefix
                + [c + proto.CODEC_OFFSET for c in codes[a:b]]
                + [proto.MUSIC_END]
            )
            ks, vs = self.model.prefill_kv(ar)
            st = noise[a:b]
            for k in range(steps):
                self._check()
                t = 1.0 - k * dt
                v1 = self.model.velocity(st, t, ks, vs)
                mid = st - v1 * (dt / 2)
                mx.eval(mid)
                done += 1
                prog("latents", done, total)
                self._check()
                v2 = self.model.velocity(mid, t - dt / 2, ks, vs)
                st = st - v2 * dt
                mx.eval(st)
                done += 1
                prog("latents", done, total)
            if not bool(mx.all(mx.isfinite(st)).item()):
                raise RuntimeError("flow matching produced non-finite latents")
            out.append(st.astype(mx.float32))
            del ks, vs
        return mx.concatenate(out, axis=0)
