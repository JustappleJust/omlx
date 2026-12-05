# SPDX-License-Identifier: Apache-2.0
"""YuE2 request protocol ("yue2-native-v1").

The reserved ids, how a request becomes the AR prefix, and the per-step
token pick of the two decode phases. Ported from the reference
(multimodal-art-projection/YuE) as spelled out by vpipe's yue2-protocol
(Apache-2.0).

A song is three passes over one checkpoint:

1. ABC -- the AR weights write a score in ABC notation (skipped for
   ``cot="off"`` or when the caller supplies a score).
2. SEM -- the same weights write one semantic codec token per 25 Hz frame,
   ending at MUSIC_END. Its length is the song's length.
3. NAR -- the second set of layer weights turns those tokens into 64-wide
   VAE latents by flow matching.
"""

from __future__ import annotations

import base64
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

try:
    import tiktoken
except ImportError:
    tiktoken = None

EOD = 151643  # <|endoftext|>, also BOS
ABC_START = 151847
ABC_END = 151848
MUSIC_START = 151851
MUSIC_END = 151852
CODEC_OFFSET = 151853
CODEC_SIZE = 32768
VOCAB = 184704
CONTEXT = 24576
LATENT_DIM = 64
LATENTS_PER_SECOND = 25  # 48 kHz / 1920-sample VAE hop

COTS = ("off", "melody", "full")

_INSTRUCTIONS = {
    "off": "Generate music with codec tokens from the given conditions.",
    "melody": (
        "Generate a melody-only ABC transcription without chord symbols, then "
        "generate music with codec tokens from the given conditions."
    ),
    "full": (
        "Generate a chord-annotated ABC transcription, then generate music with "
        "codec tokens from the given conditions."
    ),
}

_QWEN_PAT = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?"
    r"[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def tiktoken_specials() -> list[str]:
    """The specials after the 151643 ordinary ranks, in id order."""
    s = [
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<R>",
        "<S>",
        "<X>",
        "<mask>",
        "<sep>",
    ]
    s += [f"<extra_{i}>" for i in range(200)]
    # The reference overwrites two extras in place: <abc> lands at EOD + 204.
    s[204] = "<abc>"
    s[205] = "</abc>"
    return s


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


class Yue2Tokenizer:
    """``qwen.tiktoken`` text tokenizer (ordinary text only; the music and
    codec ids exist only in the model's vocabulary)."""

    def __init__(self, path: Path | str):
        if tiktoken is None:
            raise ImportError("YuE2 needs tiktoken: pip install 'omlx[music]'")
        ranks: dict[bytes, int] = {}
        for line in Path(path).read_bytes().splitlines():
            if not line:
                continue
            tok, rank = line.split()
            ranks[base64.b64decode(tok)] = int(rank)
        specials = {t: EOD + i for i, t in enumerate(tiktoken_specials())}
        self._enc = tiktoken.Encoding(
            name="yue2-qwen",
            pat_str=_QWEN_PAT,
            mergeable_ranks=ranks,
            special_tokens=specials,
        )
        self.n_ordinary = len(ranks)

    def encode(self, text: str) -> list[int]:
        # Specials are never parsed out of user text.
        return self._enc.encode_ordinary(text)

    def decode(self, ids: list[int]) -> str:
        return self._enc.decode(
            [i for i in ids if i < self.n_ordinary], errors="replace"
        )


@dataclass
class Sampling:
    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = 100
    repetition_penalty: float = 1.2
    penalty_window: int = 50
    min_tokens: int = 200
    max_tokens: int = 9000

    @classmethod
    def abc_default(cls) -> Sampling:
        return cls(0.7, 0.9, 30, 1.005, 100, 32, 4096)

    @classmethod
    def semantic_default(cls) -> Sampling:
        return cls()

    @classmethod
    def from_config(cls, base: Sampling, d: dict | None) -> Sampling:
        """Overlay ``mlx_yue2.generation.{abc,semantic}`` keys."""
        if not d:
            return base
        names = {
            "temperature": "temperature",
            "top_p": "top_p",
            "top_k": "top_k",
            "repetition_penalty": "repetition_penalty",
            "penalty_window": "penalty_window",
            "window": "penalty_window",
            "min_tokens": "min_tokens",
            "min": "min_tokens",
            "max_tokens": "max_tokens",
            "max": "max_tokens",
        }
        kw = {f: getattr(base, f) for f in base.__dataclass_fields__}
        for k, v in d.items():
            if k in names and isinstance(v, (int, float)):
                kw[names[k]] = type(kw[names[k]])(v)
        return cls(**kw)

    def validate(self) -> None:
        if not 0.0 <= self.temperature <= 5.0:
            raise ValueError("temperature must be in [0, 5]")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        if self.top_k < 1:
            raise ValueError("top_k must be >= 1")
        if self.repetition_penalty <= 0:
            raise ValueError("repetition_penalty must be > 0")
        if not 1 <= self.penalty_window <= 100:
            raise ValueError("penalty_window must be in [1, 100]")
        if self.max_tokens < 1 or not 0 <= self.min_tokens <= self.max_tokens:
            raise ValueError("require 0 <= min_tokens <= max_tokens, max_tokens >= 1")


@dataclass
class Request:
    style: str = ""
    lyrics: str = ""
    abc: str = ""  # a supplied score; empty => the model plans one
    cot: str = "full"
    seed: int = 831001
    cfg_scale: float = -1.0  # < 0 => protocol default

    def guidance(self) -> float:
        """Text guidance of the semantic phase (the ABC phase is never guided)."""
        if self.cfg_scale >= 0:
            return self.cfg_scale
        return 1.01 if self.cot == "off" else 1.0

    def text(self) -> str:
        return nfc(
            f"{_INSTRUCTIONS[self.cot]}\n[Tags]\n{self.style}\n"
            f"[Lyrics]\n{self.lyrics}\n"
        )

    def validate(self) -> None:
        if self.cot not in COTS:
            raise ValueError(f"cot must be one of {COTS}")
        if self.abc and self.cot == "off":
            raise ValueError("a supplied ABC score needs cot 'melody' or 'full'")
        if self.cfg_scale >= 0 and self.cfg_scale > 20:
            raise ValueError("cfg_scale must be in [0, 20]")


def token_prefix(
    r: Request, tok: Yue2Tokenizer, abc_ids: list[int] | None = None
) -> list[int]:
    p = [EOD] + tok.encode(r.text())
    if r.cot == "off":
        return p + [ABC_START, ABC_END, MUSIC_START]
    if abc_ids is None:
        if not r.abc:
            return p + [ABC_START]
        abc_ids = tok.encode(nfc(r.abc))
    return p + [ABC_START] + list(abc_ids) + [ABC_END, MUSIC_START]


def negative_prefix(
    r: Request, tok: Yue2Tokenizer, abc_ids: list[int] | None = None
) -> list[int]:
    p = [EOD] + tok.encode(nfc(_INSTRUCTIONS[r.cot]))
    if r.cot == "off":
        return p + [MUSIC_START]
    if abc_ids is None:
        abc_ids = tok.encode(nfc(r.abc))
    return p + [ABC_START] + list(abc_ids) + [ABC_END, MUSIC_START]


def chunk_ranges(
    frames: int, prefix_tokens: int, context: int = CONTEXT
) -> list[tuple[int, int]]:
    size = min((context - prefix_tokens - 3) // 2, CONTEXT)
    if frames < 1 or size < 1:
        return []
    return [(a, min(a + size, frames)) for a in range(0, frames, size)]


@dataclass(frozen=True)
class Window:
    row0: int
    rows: int
    end: int


def phase_window(phase: str) -> Window:
    if phase == "abc":
        return Window(0, ABC_END + 1, ABC_END)
    # MUSIC_END sits just below the codec block: one window holds both.
    return Window(MUSIC_END, CODEC_OFFSET + CODEC_SIZE - MUSIC_END, MUSIC_END)


def _bf16(x: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even float32 -> bf16 -> float32."""
    x = np.asarray(x, dtype=np.float32)
    u = x.view(np.uint32).astype(np.uint64)
    finite = (u & 0x7F800000) != 0x7F800000
    r = ((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000).astype(np.uint32)
    out = np.where(finite, r, x.view(np.uint32)).astype(np.uint32)
    return out.view(np.float32)


@dataclass
class TokenPicker:
    """The reference's ``distribution()`` over one phase's window.

    Vocabulary mask, the end id barred before ``min_tokens``, the windowed
    repetition penalty, then argmax (temperature 0) or temperature ->
    top-k -> top-p -> a draw. ``legacy`` is cot=off's bf16 penalty
    arithmetic and keep-three top-p. Reproducible for a seed; not the
    reference's song for that seed.
    """

    phase: str
    sampling: Sampling
    seed: int
    legacy: bool = False
    history: list[int] = field(default_factory=list)

    def __post_init__(self):
        self.window = phase_window(self.phase)
        self._rng = np.random.Generator(np.random.PCG64(self.seed))

    def accept(self, token_id: int) -> None:
        self.history.append(token_id)

    def pick(self, logits: np.ndarray, step: int) -> int:
        w, s = self.window, self.sampling
        sc = np.array(logits, dtype=np.float32, copy=True)
        if self.phase == "abc":
            sc[EOD - w.row0 : ABC_END - w.row0] = -np.inf
        if step < s.min_tokens:
            sc[w.end - w.row0] = -np.inf

        if s.repetition_penalty != 1.0 and self.history:
            recent = np.asarray(self.history[-s.penalty_window :]) - w.row0
            recent = recent[(recent >= 0) & (recent < w.rows)]
            if recent.size:
                ids, cnt = np.unique(recent, return_counts=True)
                a = np.power(np.float32(s.repetition_penalty), cnt.astype(np.float32))
                x = sc[ids]
                if self.legacy:
                    a = _bf16(a)
                    sc[ids] = _bf16(np.where(x < 0, x * a, x / a))
                else:
                    sc[ids] = np.where(x < 0, x * a, x / a)

        if s.temperature == 0.0:
            return w.row0 + int(np.argmax(sc))

        finite = np.isfinite(sc)
        if not finite.any():
            return w.end
        idx = np.nonzero(finite)[0]
        vals = sc[idx]
        if s.temperature != 1.0:
            vals = vals / np.float32(s.temperature)
            if self.legacy:
                vals = _bf16(vals)
        # top-k keeps everything at the k-th value, ties included.
        k = min(s.top_k, vals.size)
        thr = np.partition(vals, vals.size - k)[vals.size - k]
        keep = vals >= thr
        idx, vals = idx[keep], vals[keep]
        order = np.lexsort((idx, -vals))  # value desc, id asc
        idx, vals = idx[order], vals[order].astype(np.float64)
        p = np.exp(vals - vals[0])
        p /= p.sum()
        if s.top_p < 1.0:
            keep_min = 3 if self.legacy else 1
            before = np.concatenate(([0.0], np.cumsum(p)[:-1]))
            drop = (np.arange(p.size) >= keep_min) & (before > s.top_p)
            if drop.any():
                kept = int(np.argmax(drop))
                p = p[:kept] / p[:kept].sum()
                idx = idx[:kept]
        u = self._rng.random()
        j = int(np.searchsorted(np.cumsum(p), u, side="right"))
        return w.row0 + int(idx[min(j, idx.size - 1)])


def cfg_combine(cond: np.ndarray, uncond: np.ndarray, scale: float) -> np.ndarray:
    """u + s * (c - u), rounded to bf16 after each op as the reference does."""
    d = _bf16(cond - uncond)
    m = _bf16(np.float32(scale) * d)
    return _bf16(uncond + m)
