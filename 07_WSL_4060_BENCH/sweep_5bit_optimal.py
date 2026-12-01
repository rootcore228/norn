"""Close the 4.63 - 5.50 bit/weight hole in Gate 1 with real 5-bit codecs.

WHY THIS FILE EXISTS
--------------------
`04_EVIDENCE/phase5/a_formats.json` has formats from 4.125 to 5.5003 b/w, and the
5.5003 row (`P_uniform_g32_i5`, PPL ratio 1.0324, CI [1.0260, 1.0389]) is the
frame that *clears* the Gate-1 threshold of 1.05. Everything between 4.63 and
5.50 is unmeasured, so nobody knows whether 5 bits are needed or whether a
smarter 5-bit format at 4.9 b/w would do. `06_NEXT/ROADMAP.md` step 4 asks for
exactly this sweep; it is a CPU job that takes tens of minutes per model, and a
4060 runs it much faster.

This script is standalone on purpose: copy the directory to the GPU machine and
`./run_bench.sh` runs it there. It does not import the repository.

THE FORMATS
-----------
  E_superblock_i5   5-bit unsigned codes, superblock 128 (divides 896 = 7x128
                    and 4864 = 38x128, so unlike the old SB=256 there is no
                    half-empty superblock on the 24 layers that are 896 wide),
                    one fp16 scale per superblock, one 5-bit unsigned
                    sub-minimum per 64-weight sub-block. 5.250 b/w.
  P_lloyd_g32_i5    32-level Lloyd-Max codebook, fp16 scale per 32 weights,
                    scale = amax/max(centroid). 5.500 b/w.
  P_lloyd_g64_i5    the same codebook with 64-weight groups. 5.250 b/w.
  D_asym_g64_i5     unsigned codes, fp16 scale + 8-bit zero point per 64. 5.375.
  D_asym_g128_i5    the same with 128-weight groups. 5.188 b/w.
  P_uniform_g32_i5  control, already published at 1.0324. 5.500 b/w.
  P_uniform_g64_i5  control at exactly the same 5.250 b/w as E_superblock_i5
                    and P_lloyd_g64_i5, so those two are judged against a plain
                    uniform quantiser of equal rate rather than against nothing.

If the first control does not reproduce ~1.0324 the harness (corpus, windows,
scoring, bootstrap) differs from the one that produced `a_formats.json`, the new
rows are not comparable, and the artefact says so in `harness_check`.

WHAT IS REAL, AND WHAT IS ONLY SIMULATED
----------------------------------------
* `packed_bytes` is the length of an actually packed bitstream produced by
  `pack_bits()`; `bits_per_weight` is `8 * packed_bytes / n_weights`, not
  `5 + overhead` arithmetic. Every codec is checked at encode time: the payload
  is decoded again and compared with the reconstruction the encoder computed
  inline, so a packing bug cannot hide behind a plausible number.
* The FFN weights of the loaded model are **physically overwritten** with the
  dequantised values for the duration of a perplexity run, then restored in a
  `finally`. The perplexity is the model's own.
* Perplexity is measured on the same two regions as `a_formats.json`: 20 windows
  of 512 tokens starting at window 0 and window 300 of a WikiText-2 test
  tokenisation, scoring all positions except the first.
* Provenance is SIMULATED: real weights, real codecs, real perplexity, but the
  array that would hold the codes is a numpy buffer.

Run on the GPU machine:
    ./run_bench.sh                 # probe + energy + this sweep
    ./run_bench.sh sweep           # this sweep only
or:
    python sweep_5bit_optimal.py                     # every format, both regions
    python sweep_5bit_optimal.py --formats P_lloyd_g64_i5
    python sweep_5bit_optimal.py --limit-windows 2   # smoke test
    python sweep_5bit_optimal.py --self-test         # codecs only, no model
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

import bench_env

SEED = 20261113
CONTEXT = 512
WINDOWS_PER_REGION = 20
REGION2_FIRST_WINDOW = 300
TARGET_RATIO = 1.05
BITS_BUDGET = 5.5
N_BOOT = 4000
MODEL_NAME = "Qwen/Qwen2.5-0.5B"

#: SHA-256 of the corpus the published numbers were measured on. A different
#: corpus still yields valid ratios (the baseline is recomputed in-process) but
#: they are not directly comparable, and the artefact says which case it is.
REPO_CORPUS_SHA256 = (
    "696cca6b65a171b0a358a4be6732cdfdf2dd6164a32e20fd70e3c13fc4dfae83"
)

FFN_NAMES = ("gate_proj", "up_proj", "down_proj")


# --------------------------------------------------------------------------- #
# Bit packing — the only place bits_per_weight can come from
# --------------------------------------------------------------------------- #
def pack_bits(codes: np.ndarray, bits: int) -> bytes:
    """Pack unsigned codes LSB-first into a byte buffer.

    LSB-first within each word, words in order, concatenated — what a hardware
    packer does and what `unpack_bits` inverts. Only whole bytes are emitted, so
    the last byte is zero-padded and `bits_per_weight` is pessimistic, never
    optimistic.
    """
    if not 1 <= bits <= 32:
        raise ValueError(f"bits must be in 1..32, got {bits}")
    c = np.asarray(codes).astype(np.uint64).reshape(-1)
    if c.size == 0:
        return b""
    limit = np.uint64(1) << np.uint64(bits)
    if int(c.max()) >= int(limit):
        raise ValueError(f"code {int(c.max())} does not fit in {bits} bits")
    n_bytes = (c.size * bits + 7) // 8
    out = np.zeros(n_bytes, dtype=np.uint8)
    offsets = np.arange(c.size, dtype=np.int64) * bits
    byte_idx = offsets // 8
    bit_idx = (offsets % 8).astype(np.uint64)
    span = (offsets % 8 + bits + 7) // 8
    for k in range(1, int(span.max()) + 1):
        sel = span >= k
        shifted = (c[sel] << bit_idx[sel]) >> np.uint64(8 * (k - 1))
        byte = (shifted & np.uint64(0xFF)).astype(np.uint8)
        np.bitwise_or.at(out, byte_idx[sel] + (k - 1), byte)
    return out.tobytes()


def unpack_bits(buf: bytes, bits: int, n: int) -> np.ndarray:
    """Inverse of `pack_bits`."""
    if not 1 <= bits <= 32:
        raise ValueError(f"bits must be in 1..32, got {bits}")
    if n < 0:
        raise ValueError("n must be non-negative")
    need = (n * bits + 7) // 8
    if len(buf) < need:
        raise ValueError(f"buffer holds {len(buf)} bytes, need {need}")
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    raw = np.frombuffer(bytes(buf[:need]), dtype=np.uint8)
    offsets = np.arange(n, dtype=np.int64) * bits
    byte_idx = offsets // 8
    bit_idx = offsets % 8
    span = (bit_idx + bits + 7) // 8
    acc = np.zeros(n, dtype=np.uint64)
    for k in range(1, int(span.max()) + 1):
        sel = span >= k
        chunk = raw[byte_idx[sel] + (k - 1)].astype(np.uint64)
        acc[sel] |= chunk << np.uint64(8 * (k - 1))
    # Each code was deposited already shifted left by its bit offset, so the
    # accumulated byte window must be shifted back before masking.
    acc >>= bit_idx.astype(np.uint64)
    mask = (np.uint64(1) << np.uint64(bits)) - np.uint64(1)
    return (acc & mask).astype(np.int64)


def f16_bits(values) -> bytes:
    return np.asarray(values, dtype="<f2").tobytes()


def read_f16(buf: bytes, offset: int, n: int) -> tuple[np.ndarray, int]:
    end = offset + 2 * n
    if end > len(buf):
        raise ValueError("truncated fp16 segment")
    arr = np.frombuffer(bytes(buf[offset:end]), dtype="<f2").astype(np.float64)
    return arr, end


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


# --------------------------------------------------------------------------- #
# Encoded payload
# --------------------------------------------------------------------------- #
@dataclass
class Encoded:
    """One tensor's packed representation.

    ``payload`` is the real byte string. ``bits_per_weight`` divides its length
    by the number of weights *stored by the tensor* — padding is counted in the
    numerator and excluded from the divisor, the pessimistic reading.
    """

    name: str
    payload: bytes
    shape: tuple[int, ...]
    meta: dict = field(default_factory=dict)

    @property
    def n_weights(self) -> int:
        return int(np.prod(self.shape))

    @property
    def n_bytes(self) -> int:
        return len(self.payload)

    @property
    def bits_per_weight(self) -> float:
        return 8.0 * len(self.payload) / self.n_weights


class Codec:
    """Interface every codec implements, with the packing check built in.

    `encode` must return the payload *and* the reconstruction it expects; this
    class then decodes the payload and requires exact equality. That is what
    makes `packed_bytes` trustworthy: a bit-order bug shows up as a test failure
    at encode time instead of as a suspiciously good SQNR.
    """

    name: str = "abstract"
    bits: int = 5

    def encode(self, w: np.ndarray) -> Encoded:  # pragma: no cover - interface
        raise NotImplementedError

    def decode(self, enc: Encoded) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def check(self, w: np.ndarray) -> tuple[Encoded, np.ndarray]:
        enc = self.encode(w)
        rec = self.decode(enc)
        if rec.shape != np.shape(w):
            raise AssertionError(
                f"{self.name}: decoded shape {rec.shape} != {np.shape(w)}")
        if not np.array_equal(rec, self.expected(w)):
            raise AssertionError(
                f"{self.name}: payload does not round-trip; packing is wrong")
        return enc, rec

    def expected(self, w: np.ndarray) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def _pad(self, flat: np.ndarray, group: int) -> tuple[np.ndarray, int]:
        pad = (-flat.size) % group
        if pad:
            flat = np.concatenate([flat, np.zeros(pad, dtype=flat.dtype)])
        return flat, pad


# --------------------------------------------------------------------------- #
# Codec 1 — 5-bit unsigned superblock with an unsigned sub-minimum
# --------------------------------------------------------------------------- #
class SuperblockI5(Codec):
    """5-bit unsigned codes, superblock 128, sub-block 64, 5-bit sub-minimum.

    The old `E_superblock` used SB=256/SUB=32, and 896 = 3*256 + 128, so every
    896-wide layer carried a half-full superblock — a padding tax on the matrix
    that appears 24 times in the model. 128 divides both 896 (7x) and 4864
    (38x), so the tax is zero here.

    The sub-minimum is stored unsigned (0..31): a sub-block that is not
    symmetric about zero spends code space on the side it needs instead of
    wasting half of it. Layout per superblock: fp16 scale, then the
    `superblock/subblock` sub-minimums packed contiguously at 5 bits each, then
    all 128 codes at 5 bits each.
    """

    name = "E_superblock_i5"
    bits = 5
    qmax = 31

    def __init__(self, superblock: int = 128, subblock: int = 64) -> None:
        if superblock % subblock:
            raise ValueError("superblock must be a multiple of subblock")
        self.superblock = superblock
        self.subblock = subblock
        self.n_sub = superblock // subblock

    def _quantise(self, w: np.ndarray):
        flat = np.asarray(w, dtype=np.float64).reshape(-1)
        flat, pad = self._pad(flat, self.superblock)
        blocks = flat.reshape(-1, self.superblock)
        sub = blocks.reshape(-1, self.n_sub, self.subblock)

        # The step is set by the WIDEST sub-block in the superblock: 32 levels
        # spanning [min, max] needs d = span/31. A sub-block that is narrower
        # simply occupies a sub-range of its codes. Using amax/31 instead would
        # halve the usable resolution of a symmetric sub-block, because the
        # unsigned sub-minimum has no sign to spend.
        span = np.max(sub, axis=2) - np.min(sub, axis=2)
        span_max = np.max(span, axis=1)
        scale = np.where(span_max > 0, span_max / self.qmax, 1.0)
        scale16 = scale.astype(np.float16).astype(np.float64)
        d = scale16[:, None, None]

        # Unsigned sub-minimum: a magnitude, so `q - m` can only reach down.
        m = np.clip(np.rint(-np.min(sub, axis=2) / scale16[:, None]),
                    0, self.qmax)
        codes = np.clip(np.rint(sub / d) + m[:, :, None], 0, self.qmax)
        codes = codes.astype(np.int64)
        vals = (codes - m[:, :, None]) * d
        return scale16, m.astype(np.int64), codes, vals.reshape(-1), pad

    def expected(self, w: np.ndarray) -> np.ndarray:
        _, _, _, flat, _ = self._quantise(w)
        return flat[:np.asarray(w).size].reshape(np.shape(w))

    def encode(self, w: np.ndarray) -> Encoded:
        scale16, m, codes, _, pad = self._quantise(w)
        n_sb = int(scale16.size)
        # Three contiguous segments, each packed in one vectorised call. The
        # per-superblock loop this replaces issued ~100k tiny pack calls on a
        # 4.4 M-weight tensor and dominated the sweep's runtime.
        #   seg0: n_sb fp16 scales            (2*n_sb bytes)
        #   seg1: n_sb*n_sub unsigned minima  (5 bits each)
        #   seg2: n_sb*superblock codes       (5 bits each)
        payload = bytearray()
        payload += f16_bits(scale16)
        payload += pack_bits(m.reshape(-1), 5)
        payload += pack_bits(codes.reshape(-1), self.bits)
        meta = {"superblock": self.superblock, "subblock": self.subblock,
                "n_superblocks": n_sb, "pad_weights": pad,
                "layout": "scales | minima | codes",
                "scale": "fp16 per superblock",
                "sub_min": "5-bit unsigned per sub-block"}
        return Encoded(self.name, bytes(payload), np.shape(w), meta)

    def decode(self, enc: Encoded) -> np.ndarray:
        buf = enc.payload
        n_sb = enc.meta["n_superblocks"]
        scale, off = read_f16(buf, 0, n_sb)
        n_min_bytes = _ceil_div(n_sb * self.n_sub * 5, 8)
        m = unpack_bits(buf[off:off + n_min_bytes], 5, n_sb * self.n_sub)
        off += n_min_bytes
        n_code_bytes = _ceil_div(n_sb * self.superblock * self.bits, 8)
        q = unpack_bits(buf[off:off + n_code_bytes], self.bits,
                        n_sb * self.superblock)
        off += n_code_bytes
        if off != len(buf):
            raise AssertionError(f"{self.name}: {len(buf) - off} unread bytes")
        q = q.reshape(n_sb, self.superblock)
        shift = np.repeat(m.reshape(n_sb, self.n_sub), self.subblock, axis=1)
        out = (q - shift) * scale[:, None]
        return out.reshape(-1)[:enc.n_weights].reshape(enc.shape)


# --------------------------------------------------------------------------- #
# Codec 2 — Lloyd-Max, 32 levels
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=8)
def lloyd_centroids(levels: int = 32, iters: int = 200) -> tuple[float, ...]:
    """Lloyd-Max centroids for a unit Gaussian.

    Deterministic (fixed grid, no RNG), so two machines produce the same codebook
    and therefore identical bytes for identical weights.
    """
    x = np.linspace(-6.0, 6.0, 40001)
    pdf = np.exp(-0.5 * x * x)
    c = np.linspace(-3.0, 3.0, levels)
    for _ in range(iters):
        bounds = np.concatenate([[-np.inf], 0.5 * (c[1:] + c[:-1]), [np.inf]])
        idx = np.clip(np.searchsorted(bounds, x, side="right") - 1,
                      0, levels - 1)
        new = c.copy()
        for k in range(levels):
            sel = idx == k
            if not sel.any():
                continue
            w = pdf[sel]
            mass = float(w.sum())
            if mass > 0:
                new[k] = float((w * x[sel]).sum()) / mass
        new = np.sort(new)
        if np.allclose(new, c, atol=1e-12):
            c = new
            break
        c = new
    return tuple(float(v) for v in c)


class LloydMaxI5(Codec):
    """32-level non-uniform codec; fp16 scale = amax_g / max(centroid).

    The scale rule is fixed by `P_lloyd_g32` in `a_formats.json`: dividing by
    `max(centroid)` maps the outermost centroid exactly onto `amax`, so nothing
    clips by construction and the whole code space is used.
    """

    bits = 5

    def __init__(self, group: int = 32, name: str | None = None) -> None:
        self.group = group
        # The codebook that ships is fp16, so the canonical centroids ARE the
        # fp16-rounded ones. Keeping the float64 values here and rounding only in
        # the payload makes `expected()` and `decode()` disagree by 1 ulp of fp16
        # per weight — which is exactly the round-trip check's job to catch.
        self.centroids = np.asarray(
            lloyd_centroids(32), dtype=np.float16).astype(np.float64)
        self.cmax = float(np.max(self.centroids))
        self.name = name or f"P_lloyd_g{group}_i5"

    def _quantise(self, w: np.ndarray):
        flat = np.asarray(w, dtype=np.float64).reshape(-1)
        flat, pad = self._pad(flat, self.group)
        groups = flat.reshape(-1, self.group)
        amax = np.max(np.abs(groups), axis=1)
        scale16 = np.where(amax > 0, amax / self.cmax,
                           1.0).astype(np.float16).astype(np.float64)
        idx = np.empty(groups.shape, dtype=np.int64)
        step = max(1, 400_000 // self.group)
        for i in range(0, groups.shape[0], step):
            sub = groups[i:i + step] / scale16[i:i + step, None]
            d = np.abs(sub[:, :, None] - self.centroids[None, None, :])
            idx[i:i + step] = np.argmin(d, axis=2)
        vals = self.centroids[idx] * scale16[:, None]
        return scale16, idx.reshape(-1), vals.reshape(-1), pad

    def expected(self, w: np.ndarray) -> np.ndarray:
        _, _, flat, _ = self._quantise(w)
        return flat[:np.asarray(w).size].reshape(np.shape(w))

    def encode(self, w: np.ndarray) -> Encoded:
        scale16, codes, _, pad = self._quantise(w)
        payload = bytearray(f16_bits(self.centroids))
        payload += f16_bits(scale16)
        payload += pack_bits(codes, self.bits)
        meta = {"group": self.group, "pad_weights": pad,
                "codebook": "32 fp16 centroids, global, Lloyd-Max on N(0,1)",
                "scale": "fp16 per group, s = amax_g / max(centroid)"}
        return Encoded(self.name, bytes(payload), np.shape(w), meta)

    def decode(self, enc: Encoded) -> np.ndarray:
        buf = enc.payload
        cent, off = read_f16(buf, 0, 32)
        n_padded = _ceil_div(enc.n_weights, self.group) * self.group
        n_groups = n_padded // self.group
        scale, off = read_f16(buf, off, n_groups)
        n_bytes = _ceil_div(n_padded * self.bits, 8)
        codes = unpack_bits(buf[off:off + n_bytes], self.bits, n_padded)
        vals = cent[codes] * np.repeat(scale, self.group)
        return vals[:enc.n_weights].reshape(enc.shape)


# --------------------------------------------------------------------------- #
# Codec 3 — asymmetric unsigned, 5 bits
# --------------------------------------------------------------------------- #
class AsymmetricI5(Codec):
    """Unsigned N-bit codes, fp16 scale and N-bit zero point per group.

    Asymmetric because a group whose values are all positive should not lose half
    its code space to a sign it never uses. Cost at 5 bits: 24 bits of metadata
    per group (16 scale + 8 zero point), i.e. 5.375 b/w at g=64 and 5.188 b/w at
    g=128. At 4 bits the zero point is 4 bits, giving the published 4.6253 b/w
    at g=32 — the row `a_formats.json` calls `D_asym_g32`.
    """

    def __init__(self, group: int = 64, name: str | None = None,
                 bits: int = 5) -> None:
        if not 1 <= bits <= 8:
            raise ValueError(f"bits={bits} outside 1..8: the zero point is "
                             f"stored per group and must fit one byte")
        self.group = group
        self.bits = bits
        self.qmax = (1 << bits) - 1        # unsigned: 15 at 4 bits, 31 at 5
        # The published rows fix the zero-point width: 8 bits at 5-bit codes
        # (5.1875 b/w at g=128) and 4 bits at 4-bit codes (4.6253 b/w at g=32).
        # Reproducing those numbers exactly is the whole point of re-running this
        # codec on a larger model, so the width follows the published convention
        # rather than a guess.
        self.zp_bits = 8 if bits >= 5 else bits
        self.name = name or f"D_asym_g{group}_i{bits}"

    def _quantise(self, w: np.ndarray):
        flat = np.asarray(w, dtype=np.float64).reshape(-1)
        flat, pad = self._pad(flat, self.group)
        groups = flat.reshape(-1, self.group)
        lo = np.min(groups, axis=1)
        hi = np.max(groups, axis=1)
        span = hi - lo
        scale16 = np.where(span > 0, span / self.qmax,
                           1.0).astype(np.float16).astype(np.float64)
        zp = np.clip(np.rint(-lo / scale16), 0, self.qmax).astype(np.int64)
        codes = np.clip(np.rint(groups / scale16[:, None] + zp[:, None]),
                        0, self.qmax).astype(np.int64)
        vals = (codes - zp[:, None]) * scale16[:, None]
        return scale16, zp, codes.reshape(-1), vals.reshape(-1), pad

    def expected(self, w: np.ndarray) -> np.ndarray:
        _, _, _, flat, _ = self._quantise(w)
        return flat[:np.asarray(w).size].reshape(np.shape(w))

    def encode(self, w: np.ndarray) -> Encoded:
        scale16, zp, codes, _, pad = self._quantise(w)
        payload = bytearray(f16_bits(scale16))
        payload += pack_bits(zp, self.zp_bits)
        payload += pack_bits(codes, self.bits)
        meta = {"group": self.group, "pad_weights": pad, "bits": self.bits,
                "scale": "fp16 per group",
                "zero_point": f"{self.zp_bits}-bit unsigned",
                "reconstruction": f"w = s * (q - zp), q in [0, {self.qmax}]"}
        return Encoded(self.name, bytes(payload), np.shape(w), meta)

    def decode(self, enc: Encoded) -> np.ndarray:
        buf = enc.payload
        n_padded = _ceil_div(enc.n_weights, self.group) * self.group
        n_groups = n_padded // self.group
        scale, off = read_f16(buf, 0, n_groups)
        zp_bytes = _ceil_div(n_groups * self.zp_bits, 8)
        zp = unpack_bits(buf[off:off + zp_bytes], self.zp_bits, n_groups)
        off += zp_bytes
        n_bytes = _ceil_div(n_padded * self.bits, 8)
        codes = unpack_bits(buf[off:off + n_bytes], self.bits, n_padded)
        if off + n_bytes != len(buf):
            raise AssertionError(f"{self.name}: {len(buf) - off - n_bytes} "
                                 f"unread bytes")
        vals = (codes.reshape(-1, self.group) - zp[:, None]) * scale[:, None]
        return vals.reshape(-1)[:enc.n_weights].reshape(enc.shape)


# --------------------------------------------------------------------------- #
# Control — symmetric uniform 5-bit, the published format family
# --------------------------------------------------------------------------- #
class UniformInt(Codec):
    """Symmetric uniform N-bit with an fp16 scale per group (offset unsigned).

    Generalised from the 5-bit control so the same code path can reproduce the
    *published* 4-bit and 8-bit rows of `a_formats.json` on any model. That is
    the point of the scaling preset: the 4-bit row is the one that fails Gate 1
    on Qwen2.5-0.5B, and the open question is whether it fails as badly on a
    larger model. Measuring it with the same quantiser, the same groups and the
    same scoring is the only way to compare across model sizes.
    """

    def __init__(self, bits: int = 5, group: int = 32,
                 name: str | None = None) -> None:
        if not 1 <= bits <= 16:
            raise ValueError(f"bits={bits} outside 1..16")
        self.bits = bits
        self.qmax = (1 << (bits - 1)) - 1
        self.offset = 1 << (bits - 1)
        self.group = group
        self.name = name or f"P_uniform_g{group}_i{bits}"

    def _quantise(self, w: np.ndarray):
        flat = np.asarray(w, dtype=np.float64).reshape(-1)
        flat, pad = self._pad(flat, self.group)
        groups = flat.reshape(-1, self.group)
        amax = np.max(np.abs(groups), axis=1)
        scale16 = np.where(amax > 0, amax / self.qmax,
                           1.0).astype(np.float16).astype(np.float64)
        q = np.clip(np.rint(groups / scale16[:, None]), -self.qmax, self.qmax)
        q = q.astype(np.int64)
        codes = (q + self.offset).reshape(-1)
        vals = q * scale16[:, None]
        return scale16, codes, vals.reshape(-1), pad

    def expected(self, w: np.ndarray) -> np.ndarray:
        _, _, flat, _ = self._quantise(w)
        return flat[:np.asarray(w).size].reshape(np.shape(w))

    def encode(self, w: np.ndarray) -> Encoded:
        scale16, codes, _, pad = self._quantise(w)
        payload = bytearray(f16_bits(scale16))
        payload += pack_bits(codes, self.bits)
        meta = {"group": self.group, "pad_weights": pad, "qmax": self.qmax,
                "bits": self.bits, "scale": "fp16 per group",
                "codes": f"unsigned, offset by {self.offset}"}
        return Encoded(self.name, bytes(payload), np.shape(w), meta)

    def decode(self, enc: Encoded) -> np.ndarray:
        buf = enc.payload
        n_padded = _ceil_div(enc.n_weights, self.group) * self.group
        n_groups = n_padded // self.group
        scale, off = read_f16(buf, 0, n_groups)
        n_bytes = _ceil_div(n_padded * self.bits, 8)
        codes = unpack_bits(buf[off:off + n_bytes], self.bits,
                            n_padded) - self.offset
        vals = codes.reshape(-1, self.group) * scale[:, None]
        return vals.reshape(-1)[:enc.n_weights].reshape(enc.shape)


FORMAT_SPECS: dict[str, tuple[str, str, str, str]] = {
    "E_superblock_i5": (
        "5-bit unsigned codes; superblock 128 (divides 896 and 4864), fp16 "
        "scale per superblock, unsigned 5-bit sub-minimum per 64-weight "
        "sub-block",
        "w_hat = d_sb * (q - m_sub)",
        "[-d*m, d*(31-m)] per sub-block",
        "16 b/superblock + 5 b/sub-block",
    ),
    "P_lloyd_g32_i5": (
        "32-level Lloyd-Max codebook (global), fp16 scale per 32 weights",
        "w_hat = centroid[q] * s_g, s_g = amax_g / max(centroid)",
        "[-amax_g, +amax_g]: the outermost centroid maps onto amax_g",
        "64-byte codebook per tensor + 16 b/group",
    ),
    "P_lloyd_g64_i5": (
        "32-level Lloyd-Max codebook (global), fp16 scale per 64 weights",
        "w_hat = centroid[q] * s_g, s_g = amax_g / max(centroid)",
        "[-amax_g, +amax_g]",
        "64-byte codebook per tensor + 16 b/group",
    ),
    "D_asym_g64_i5": (
        "unsigned 5-bit codes; fp16 scale and 8-bit zero point per 64 weights",
        "w_hat = s_g * (q - zp_g)",
        "s_g * [-zp_g, 31 - zp_g]",
        "24 b/group",
    ),
    "D_asym_g128_i5": (
        "unsigned 5-bit codes; fp16 scale and 8-bit zero point per 128 weights",
        "w_hat = s_g * (q - zp_g)",
        "s_g * [-zp_g, 31 - zp_g]",
        "24 b/group",
    ),
    "P_uniform_g32_i5": (
        "control: symmetric 5-bit uniform, fp16 scale per 32 weights "
        "(published at PPL ratio 1.0324)",
        "w_hat = s_g * q, q in [-15, 15]",
        "[-amax_g, +amax_g]",
        "16 b/group",
    ),
    "P_uniform_g64_i5": (
        "control: symmetric 5-bit uniform, fp16 scale per 64 weights; a plain "
        "quantiser at exactly the rate of E_superblock_i5 and P_lloyd_g64_i5",
        "w_hat = s_g * q, q in [-15, 15]",
        "[-amax_g, +amax_g]",
        "16 b/group",
    ),
    # -- scaling preset: the published ladder, re-derived by the same codec ----
    "P_int8_g32": (
        "reference point: symmetric 8-bit uniform, fp16 scale per 32 weights "
        "(published at PPL ratio 1.0011)",
        "w_hat = s_g * q, q in [-127, 127]",
        "[-amax_g, +amax_g]",
        "16 b/group",
    ),
    "A_uniform_g128_4bit": (
        "the published worst-case 4-bit row: symmetric INT4, fp16 scale per 128 "
        "weights (published at PPL ratio 1.2255)",
        "w_hat = s_g * q, q in [-7, 7]",
        "[-amax_g, +amax_g]",
        "16 b/group",
    ),
    "C_uniform_g32_4bit": (
        "the published mid 4-bit row: symmetric INT4, fp16 scale per 32 weights "
        "(published at PPL ratio 1.1251)",
        "w_hat = s_g * q, q in [-7, 7]",
        "[-amax_g, +amax_g]",
        "16 b/group",
    ),
    "D_asym_g32_4bit": (
        "the published best 4-bit row: unsigned 4-bit codes, fp16 scale and "
        "4-bit zero point per 32 weights (published at PPL ratio 1.0697, "
        "4.6253 b/w)",
        "w_hat = s_g * (q - zp_g), q in [0, 15]",
        "s_g * [-zp_g, 15 - zp_g]",
        "16 b scale + 4 b zero point per group",
    ),
}


def build_formats(which: list[str] | None = None) -> dict[str, Codec]:
    """The five-bit sweep, plus the scaling preset behind `--preset scaling`.

    Two different questions live here and they must not share a default set:

    * **The 5-bit sweep** (`PRESET_5BIT`) closes the 4.63-5.50 b/w hole. Its
      cheapest point is `D_asym_g128_i5` at 5.1875 b/w, and a test pins that.
    * **The scaling preset** (`PRESET_SCALING`) asks a different question: does
      the 4-bit failure get *better* or *worse* with model size? It therefore
      needs the published 4-bit and 8-bit rows back, which cost 4.1-8.5 b/w and
      would destroy the "no format costs more than the 5.5003 control" invariant
      if they were in the default set.

    Keeping them separate is why `build_formats()` with no argument still returns
    exactly the seven formats the published artefact has.
    """
    fmt: dict[str, Codec] = {
        SuperblockI5.name: SuperblockI5(),
        "P_lloyd_g32_i5": LloydMaxI5(32, "P_lloyd_g32_i5"),
        "P_lloyd_g64_i5": LloydMaxI5(64, "P_lloyd_g64_i5"),
        "D_asym_g64_i5": AsymmetricI5(64, "D_asym_g64_i5"),
        "D_asym_g128_i5": AsymmetricI5(128, "D_asym_g128_i5"),
        "P_uniform_g32_i5": UniformInt(5, 32, "P_uniform_g32_i5"),
        "P_uniform_g64_i5": UniformInt(5, 64, "P_uniform_g64_i5"),
    }
    if which:
        missing = [w for w in which if w not in fmt]
        if missing:
            raise SystemExit(f"unknown formats {missing}; known: {sorted(fmt)}")
        fmt = {k: v for k, v in fmt.items() if k in which}
    return fmt


#: The four points that answer "does INT4 survive at scale?", in the order a
#: reader wants them: the ceiling, the failure, the best 4-bit attempt, the
#: cheapest passing format. Running only these on a 7B model costs a quarter of
#: the full sweep and answers the question that currently blocks the roadmap.
SCALING_FORMATS: tuple[str, ...] = (
    "P_int8_g32",
    "A_uniform_g128_4bit",
    "D_asym_g32_4bit",
    "P_uniform_g32_i5",
)


def build_scaling_formats(which: list[str] | None = None) -> dict[str, Codec]:
    """The published precision ladder, re-derived by the same quantiser.

    Names are the *published* ones from `a_formats.json` where the design matches
    (`A_uniform_g128`, `C_uniform_g32`, `D_asym_g32`, `P_int8_g32`), so a reader
    can put the new row next to the old one without translating. The `_4bit`
    suffixes exist only because `D_asym_g32` and `A_uniform_g128` at 4 bits would
    otherwise collide with their 5-bit namesakes in `build_formats`.
    """
    fmt: dict[str, Codec] = {
        "P_int8_g32": UniformInt(8, 32, "P_int8_g32"),
        "A_uniform_g128_4bit": UniformInt(4, 128, "A_uniform_g128_4bit"),
        "C_uniform_g32_4bit": UniformInt(4, 32, "C_uniform_g32_4bit"),
        "D_asym_g32_4bit": AsymmetricI5(32, "D_asym_g32_4bit", bits=4),
        "D_asym_g128_i5": AsymmetricI5(128, "D_asym_g128_i5"),
        "P_uniform_g32_i5": UniformInt(5, 32, "P_uniform_g32_i5"),
    }
    if which:
        missing = [w for w in which if w not in fmt]
        if missing:
            raise SystemExit(f"unknown formats {missing}; known: {sorted(fmt)}")
        fmt = {k: v for k, v in fmt.items() if k in which}
    return fmt


PRESET_5BIT = "fives"
PRESET_SCALING = "scaling"


def formats_for_preset(preset: str, which: list[str] | None = None
                       ) -> dict[str, Codec]:
    if preset == PRESET_5BIT:
        return build_formats(which)
    if preset == PRESET_SCALING:
        chosen = list(which) if which else list(SCALING_FORMATS)
        return build_scaling_formats(chosen)
    raise SystemExit(f"unknown preset {preset!r}; known: {PRESET_5BIT}, "
                     f"{PRESET_SCALING}")


def format_docs(name: str) -> dict[str, str]:
    desc, recon, rng, meta = FORMAT_SPECS[name]
    return {"description": desc, "rounding": "round-half-to-even"
            if not name.startswith("P_lloyd") else "nearest centroid",
            "signed": "see description",
            "reconstruction": recon, "representable_range": rng,
            "metadata": meta}


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def sqnr_db(ref: np.ndarray, est: np.ndarray) -> float | str:
    ref = np.asarray(ref, dtype=np.float64).ravel()
    est = np.asarray(est, dtype=np.float64).ravel()
    if ref.shape != est.shape:
        raise ValueError(f"shape mismatch {ref.shape} vs {est.shape}")
    ps = float(np.sum(ref * ref))
    pn = float(np.sum((est - ref) ** 2))
    if ps == 0.0 and pn == 0.0:
        return "undefined_0_0"
    if pn == 0.0:
        return "inf"
    if ps == 0.0:
        return "-inf"
    return float(10.0 * math.log10(ps / pn))


def nrmse(ref: np.ndarray, est: np.ndarray) -> float:
    ref = np.asarray(ref, dtype=np.float64).ravel()
    est = np.asarray(est, dtype=np.float64).ravel()
    den = float(np.linalg.norm(ref))
    num = float(np.linalg.norm(est - ref))
    if den == 0.0:
        return 0.0 if num == 0.0 else float("inf")
    return num / den


def bootstrap_ratio_ci(var_nll: list[float], base_nll: list[float],
                       n_boot: int = N_BOOT,
                       seed: int = SEED) -> tuple[float, float]:
    """Paired bootstrap over windows of exp(mean NLL difference).

    Paired because the same window appears in both arms: resampling the windows
    together removes the between-window variance that dominates an unpaired
    interval. Percentile interval at 2.5 / 97.5, matching `a_formats.json`.
    """
    a = np.asarray(var_nll, dtype=np.float64)
    b = np.asarray(base_nll, dtype=np.float64)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("paired bootstrap needs equal, non-empty samples")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, a.size, size=(n_boot, a.size))
    diffs = a[idx].mean(axis=1) - b[idx].mean(axis=1)
    lo, hi = np.percentile(np.exp(diffs), [2.5, 97.5])
    return float(lo), float(hi)


# --------------------------------------------------------------------------- #
# Model work (torch imported lazily: --self-test must not need it)
# --------------------------------------------------------------------------- #
def ffn_modules(model) -> list[tuple[str, object]]:
    import torch

    out = []
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and name.rsplit(".", 1)[-1] in FFN_NAMES:
            out.append((name, mod))
    if not out:
        raise SystemExit("no FFN Linear layers found: wrong model?")
    return out


class QuantizedFFN:
    """Physically replace FFN weights with the quantised values, then restore.

    `a_formats.json` did the same, and keeping the mechanism identical is what
    makes the ratios comparable. Restoration happens in `finally`, including on
    Ctrl-C, because leaving a model silently quantised is how a later
    measurement becomes unreproducible.

    Encoding happens one module at a time: peak extra memory is one module's
    reconstruction (~17 MB for down_proj), not 313 M weights' worth.
    """

    def __init__(self, model, codec: Codec) -> None:
        self.model = model
        self.codec = codec
        self._backup: dict[str, object] = {}
        self.stats: dict = {}

    def _encode_all(self) -> None:
        import torch

        per_module: dict[str, dict] = {}
        by_proj: dict[str, dict] = {}
        packed = weights = pad_total = 0
        ref2 = err2 = 0.0
        rail_hi = rail_lo = 0
        for name, mod in ffn_modules(self.model):
            w = mod.weight.detach().to("cpu").float().numpy()
            enc, rec = self.codec.check(w)
            err = rec - w.astype(np.float64)
            r2 = float(np.sum(w.astype(np.float64) ** 2))
            e2 = float(np.sum(err ** 2))
            proj = name.rsplit(".", 1)[-1]
            slot = by_proj.setdefault(proj, {"ref2": 0.0, "err2": 0.0})
            slot["ref2"] += r2
            slot["err2"] += e2
            packed += enc.n_bytes
            weights += enc.n_weights
            pad_total += int(enc.meta.get("pad_weights", 0))
            ref2 += r2
            err2 += e2
            # "at the rail" = reconstructed at this tensor's extreme level.
            hi, lo = float(rec.max()), float(rec.min())
            rail_hi += int(np.sum(rec >= hi - 1e-12))
            rail_lo += int(np.sum(rec <= lo + 1e-12))
            per_module[name] = {
                "bits_per_weight": enc.bits_per_weight,
                "packed_bytes": enc.n_bytes,
                "n_weights": enc.n_weights,
                "sqnr_db": sqnr_db(w, rec),
                "nrmse": nrmse(w, rec),
                "pad_weights": int(enc.meta.get("pad_weights", 0)),
            }
            self._backup[name] = mod.weight.detach().clone()
            new = torch.from_numpy(np.ascontiguousarray(rec.astype(np.float32)))
            mod.weight.data.copy_(new.to(mod.weight.dtype).to(mod.weight.device))
        self.stats = {
            "format": self.codec.name,
            "bits_per_weight": 8.0 * packed / weights,
            "packed_bytes": packed,
            "n_weights": weights,
            "pad_weights": pad_total,
            "sqnr_db": (float(10.0 * math.log10(ref2 / err2))
                        if err2 > 0 else "inf"),
            "nrmse": math.sqrt(err2 / ref2) if ref2 else 0.0,
            "sqnr_by_proj": {
                p: (float(10.0 * math.log10(d["ref2"] / d["err2"]))
                    if d["err2"] > 0 else "inf")
                for p, d in by_proj.items()},
            "clipping": {
                "frac_at_qmax": rail_hi / weights if weights else 0.0,
                "frac_at_qmin": rail_lo / weights if weights else 0.0,
                "frac_saturated": 0.0,
                "note": "fraction of weights reconstructed at their tensor's "
                        "extreme level; a nearest-level quantiser does not "
                        "saturate in the two's-complement sense",
            },
            "per_module": per_module,
        }

    def __enter__(self) -> "QuantizedFFN":
        try:
            self._encode_all()
        except BaseException:
            self._restore()
            raise
        return self

    def _restore(self) -> None:
        for name, mod in ffn_modules(self.model):
            saved = self._backup.get(name)
            if saved is not None:
                mod.weight.data.copy_(saved.to(mod.weight.dtype).to(
                    mod.weight.device))
        self._backup.clear()

    def __exit__(self, *exc) -> None:
        self._restore()


def perplexity(model, windows: list[np.ndarray], device: str) -> dict:
    import torch

    total_nll = 0.0
    total_tok = 0
    per_window: list[float] = []
    with torch.no_grad():
        for w in windows:
            ids = torch.from_numpy(np.asarray(w, dtype=np.int64)).unsqueeze(0)
            ids = ids.to(device)
            out = model(ids)
            logits = out.logits[0, :-1, :].to(torch.float32)
            targets = ids[0, 1:]
            logp = torch.log_softmax(logits, dim=-1)
            nll = -logp.gather(1, targets.unsqueeze(1)).squeeze(1)
            s = float(nll.sum())
            total_nll += s
            total_tok += int(nll.numel())
            per_window.append(s / max(int(nll.numel()), 1))
    mean_nll = total_nll / max(total_tok, 1)
    return {"perplexity": float(math.exp(mean_nll)), "mean_nll": mean_nll,
            "n_tokens": total_tok, "per_window_mean_nll": per_window}


def window_sets(ids: np.ndarray) -> dict[str, list[np.ndarray]]:
    total = ids.size // CONTEXT
    if total < WINDOWS_PER_REGION:
        raise SystemExit(
            f"corpus gives {total} windows of {CONTEXT} tokens, "
            f"need {WINDOWS_PER_REGION}")
    r1 = [ids[i * CONTEXT:(i + 1) * CONTEXT] for i in range(WINDOWS_PER_REGION)]
    start = min(REGION2_FIRST_WINDOW, total - WINDOWS_PER_REGION)
    r2 = [ids[(start + i) * CONTEXT:(start + i + 1) * CONTEXT]
          for i in range(WINDOWS_PER_REGION)]
    return {"region1": r1, "region2": r2}


def load_corpus(path: str | None) -> tuple[str, dict]:
    if path:
        text = Path(path).read_text(encoding="utf-8")
        sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
        return text, {"source": str(Path(path).resolve()), "sha256": sha,
                      "matches_repo_corpus": sha == REPO_CORPUS_SHA256}
    try:
        from datasets import load_dataset
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(
            "no --corpus given and `datasets` is not installed, so WikiText-2 "
            "cannot be fetched. Install it (pip install datasets) or pass "
            "--corpus /path/to/wikitext2_test.txt") from exc
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(row["text"] for row in ds)
    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return text, {"source": "hf:wikitext-2-raw-v1/test (rows joined by \\n\\n)",
                  "sha256": sha,
                  "matches_repo_corpus": sha == REPO_CORPUS_SHA256}


def load_model(model_name: str, device: str, dtype_name: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = {"fp32": torch.float32, "fp16": torch.float16,
             "bf16": torch.bfloat16}[dtype_name]
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=dtype, attn_implementation="eager")
    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def model_fingerprint(model, model_name: str) -> dict:
    cfg = getattr(model, "config", None)
    return {
        "name": model_name,
        "revision": getattr(cfg, "_commit_hash", None),
        "n_layers": getattr(cfg, "num_hidden_layers", None),
        "d_model": getattr(cfg, "hidden_size", None),
        "d_ff": getattr(cfg, "intermediate_size", None),
        "n_parameters": sum(p.numel() for p in model.parameters()),
    }


# --------------------------------------------------------------------------- #
# Self test (no torch, no model)
# --------------------------------------------------------------------------- #
def self_test(preset: str = PRESET_5BIT) -> int:
    rng = np.random.default_rng(SEED)
    formats = formats_for_preset(preset)
    problems: list[str] = []
    print(f"{'format':18s} {'b/w':>7s} {'bytes':>9s} {'SQNR':>7s} {'NRMSE':>8s}")

    # Two shapes: 896 wide (the divisibility bug's victim) and odd 1000 so the
    # padding path is exercised too.
    for shape in ((64, 896), (1000,)):
        print(f"-- shape {shape}")
        w = rng.normal(0.0, 0.021, size=shape)
        for name, codec in formats.items():
            enc, rec = codec.check(w)
            bpp = enc.bits_per_weight
            s = sqnr_db(w, rec)
            print(f"   {name:18s} {bpp:7.4f} {len(enc.payload):9d} "
                  f"{s if isinstance(s, str) else round(s, 2):>7} "
                  f"{nrmse(w, rec):8.5f}")
            # The rate window is preset-specific: the 5-bit sweep lives in
            # 4.0-5.6 b/w, while the scaling ladder deliberately spans 4.1-8.5.
            lo, hi = (4.0, 5.6) if preset == PRESET_5BIT else (4.0, 8.6)
            if w.size >= 4096 and not (lo <= bpp <= hi):
                problems.append(f"{name} shape {shape}: {bpp:.4f} b/w out of "
                                f"[{lo}, {hi}]")
            if not (isinstance(s, float) and s > 10.0):
                problems.append(f"{name} shape {shape}: SQNR {s}")
            if name == "E_superblock_i5" and shape == (64, 896):
                if enc.meta["pad_weights"] != 0:
                    problems.append("E_superblock_i5 still pads 896 columns")

    # Uniform control must land on the published 5.5003 b/w.
    enc = build_formats(["P_uniform_g32_i5"])["P_uniform_g32_i5"].encode(
        rng.normal(size=(256, 896)))
    if abs(enc.bits_per_weight - 5.5003) > 0.002:
        problems.append(f"control b/w {enc.bits_per_weight:.4f} != 5.5003")

    # The scaling ladder must reproduce the published 4- and 8-bit rates too;
    # those are the rows the model-size comparison is measured against.
    published_scaling = {"A_uniform_g128_4bit": 4.1253,
                         "C_uniform_g32_4bit": 4.5003,
                         "D_asym_g32_4bit": 4.6253,
                         "P_int8_g32": 8.5002}
    for name, expected in published_scaling.items():
        got = build_scaling_formats([name])[name].encode(
            rng.normal(0.0, 0.021, size=(256, 896))).bits_per_weight
        if abs(got - expected) > 0.002:
            problems.append(f"{name}: {got:.4f} b/w != published {expected}")

    # Model-scale rate: the 5.5003 b/w control in a_formats.json is the row that
    # already clears Gate 1, so no new format may cost more than it. Comparing
    # against 5.5 exactly would fail the control itself (its own 64-byte metadata
    # puts it at 5.5003), which would be a check that rejects the reference.
    rate_reference = 5.5003
    model_shape = (4864, 896)  # one real gate_proj tensor: 4.36 M weights
    w_model = rng.normal(0.0, 0.021, size=model_shape)
    for name, codec in formats.items():
        bpp = codec.encode(w_model).bits_per_weight
        print(f"   model-scale {name:18s} {bpp:6.4f} b/w")
        if preset == PRESET_5BIT and bpp > rate_reference + 1e-3:
            problems.append(f"{name}: {bpp:.4f} b/w costs more than the "
                            f"{rate_reference} b/w control")

    # Packing itself.
    for bits, n in ((5, 1000), (5, 7), (5, 1), (3, 13), (8, 3)):
        codes = rng.integers(0, 1 << bits, size=n)
        buf = pack_bits(codes, bits)
        if len(buf) != (n * bits + 7) // 8:
            problems.append(f"bit length wrong at bits={bits} n={n}")
        if not np.array_equal(codes, unpack_bits(buf, bits, n)):
            problems.append(f"pack/unpack mismatch at bits={bits} n={n}")
    try:
        pack_bits(np.array([32]), 5)
        problems.append("pack_bits accepted a code that does not fit")
    except ValueError:
        pass
    try:
        unpack_bits(b"\x00", 5, 100)
        problems.append("unpack_bits accepted a short buffer")
    except ValueError:
        pass

    # Lloyd codebook is deterministic and monotone.
    c = lloyd_centroids(32)
    if len(c) != 32 or list(c) != sorted(c):
        problems.append("Lloyd codebook is not 32 sorted centroids")
    if lloyd_centroids(32) != c:
        problems.append("Lloyd codebook is not deterministic")

    if problems:
        print("\nSELF TEST FAILED")
        for p in problems:
            print("  -", p)
        return 1
    print("\nself test: OK")
    return 0


# --------------------------------------------------------------------------- #
# Output naming
# --------------------------------------------------------------------------- #
def default_out_name(model: str, preset: str, dtype_name: str,
                     device: str) -> str:
    """Name the artefact after what produced it.

    The old script always wrote ``sweep_5bit_optimal.json``, so a 7B fp16 run
    would have overwritten a 0.5B fp32 run with no trace. The model tail, the
    dtype and the preset all move the numbers, so all three are in the name.
    """
    tail = model.rstrip("/").rsplit("/", 1)[-1]
    slug = re.sub(r"[^A-Za-z0-9]+", "_", tail).strip("_").lower() or "model"
    return f"sweep_{slug}_{preset}_{dtype_name}_{device}.json"


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--formats", nargs="*", default=None)
    ap.add_argument("--preset", choices=(PRESET_5BIT, PRESET_SCALING),
                    default=PRESET_5BIT,
                    help="fives: the 4.63-5.50 b/w sweep (default); "
                         "scaling: the 4/5/8-bit ladder used to compare model "
                         "sizes")
    ap.add_argument("--model", default=MODEL_NAME)
    ap.add_argument("--corpus", default=None,
                    help="path to wikitext2_test.txt; downloaded if omitted")
    ap.add_argument("--device", default=None, help="cuda|cpu (auto by default)")
    ap.add_argument("--dtype", choices=("auto", "fp32", "fp16", "bf16"),
                    default="fp32",
                    help="fp32 matches a_formats.json exactly and is the "
                         "default; 'auto' falls back to fp16 when fp32 does not "
                         "fit the card, and the artefact records which ran")
    ap.add_argument("--limit-windows", type=int, default=None,
                    help="smoke test: use the first N windows of each region")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--regions", nargs="*", default=["region1", "region2"],
                    choices=["region1", "region2"])
    ap.add_argument("--out", default=None,
                    help="default: sweep_<model-slug>_<preset>.json")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        return self_test(args.preset)

    # Resolve and validate the format set BEFORE importing torch: a typo in
    # --formats must produce "unknown formats [...]", not "No module named
    # torch", which is what it looked like while this ran after the import.
    formats = formats_for_preset(args.preset, args.formats)

    import torch

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}", flush=True)
    if device == "cpu":
        print("note: no GPU visible — correct on a CPU-only machine, but this "
              "sweep is what the GPU is for", flush=True)

    # The dtype is part of the measurement, not a speed knob: a fp16 baseline is
    # a different baseline. 'auto' picks fp32 when it fits and says so.
    dtype_name = args.dtype
    dtype_table: dict = {}
    if dtype_name == "auto":
        from transformers import AutoConfig
        free_gib = (torch.cuda.mem_get_info()[0] / 1024**3
                    if device == "cuda" else 1e9)
        cfg = AutoConfig.from_pretrained(args.model)
        n_params = bench_env.estimate_params(cfg)
        dtype_name, dtype_table = bench_env.pick_dtype(
            n_params, free_gib, context=CONTEXT)
        print(f"free {free_gib:.2f} GiB, ~{n_params / 1e9:.2f}B params "
              f"-> dtype {dtype_name}", flush=True)
    if device == "cuda" and dtype_name == "fp32":
        print("note: fp32 on the GPU is ~2x the memory of fp16; 'auto' chooses "
              "it only when it fits", flush=True)

    text, corpus_info = load_corpus(args.corpus)
    print(f"corpus sha256 {corpus_info['sha256']} "
          f"(matches published: {corpus_info['matches_repo_corpus']})", flush=True)

    t_start = time.time()
    model, tok = load_model(args.model, device, dtype_name)
    ids = np.asarray(tok(text, return_tensors=None).input_ids, dtype=np.int64)
    sets = window_sets(ids)
    if args.limit_windows:
        sets = {k: v[:args.limit_windows] for k, v in sets.items()}
    fingerprint = hashlib.sha256(
        b"".join(w.tobytes() for w in sets["region1"] + sets["region2"])
    ).hexdigest()[:32]
    print(f"windows per region: {[len(v) for v in sets.values()]}, "
          f"fingerprint {fingerprint}", flush=True)

    baseline: dict[str, dict] = {}
    for region in args.regions:
        r = perplexity(model, sets[region], device)
        baseline[region] = r
        print(f"baseline {region}: ppl {r['perplexity']:.4f}", flush=True)

    rows: list[dict] = []
    stats_by_format: dict[str, dict] = {}
    for fmt_name, codec in formats.items():
        t0 = time.time()
        print(f"\n=== {fmt_name} ===", flush=True)
        with QuantizedFFN(model, codec) as q:
            st = q.stats
            stats_by_format[fmt_name] = st
            print(f"  {st['bits_per_weight']:.4f} b/w, SQNR {st['sqnr_db']} dB, "
                  f"{st['packed_bytes']} bytes, pad {st['pad_weights']}",
                  flush=True)
            for region in args.regions:
                m = perplexity(model, sets[region], device)
                base = baseline[region]
                ratio = m["perplexity"] / base["perplexity"]
                lo, hi = bootstrap_ratio_ci(m["per_window_mean_nll"],
                                            base["per_window_mean_nll"],
                                            n_boot=args.n_boot)
                rows.append({
                    "format": fmt_name,
                    "region": region,
                    "windows": len(sets[region]),
                    "ppl": m["perplexity"],
                    "ppl_ratio": ratio,
                    "ci95": [lo, hi],
                    "nll": m["mean_nll"],
                    "n_tokens": m["n_tokens"],
                    "bits_per_weight": st["bits_per_weight"],
                    "sqnr_db": st["sqnr_db"],
                    "nrmse": st["nrmse"],
                    "sqnr_by_proj": st["sqnr_by_proj"],
                    "clipping": st["clipping"],
                    "packed_bytes": st["packed_bytes"],
                    "provenance": "SIMULATED",
                    "window_fingerprint": fingerprint,
                })
                print(f"  {region}: ppl {m['perplexity']:.4f} ratio {ratio:.4f} "
                      f"CI [{lo:.4f}, {hi:.4f}]", flush=True)
        print(f"  {time.time() - t0:.1f} s", flush=True)

    control = [r for r in rows if r["format"] == "P_uniform_g32_i5"]
    windows = sorted({r["windows"] for r in rows}) if rows else []
    # A control check is only meaningful at the published window count: the
    # 1.0324 figure was measured on 20 windows per region, and one window has a
    # different baseline. Saying "not comparable" there is correct, but it must
    # not read as "the harness is broken".
    full_windows = bool(windows) and min(windows) >= WINDOWS_PER_REGION
    matches = (all(abs(r["ppl_ratio"] - 1.0324) < 0.01 for r in control)
               if control else None)
    harness_check = {
        "control_format": "P_uniform_g32_i5",
        "published_ratio": 1.0324,
        "measured_ratio": {r["region"]: r["ppl_ratio"] for r in control} or None,
        "windows_per_region": windows,
        "comparable_window_count": full_windows,
        "harness_matches_publication": matches if full_windows else None,
        "verdict": ("reproduces the published control"
                    if matches and full_windows else
                    "not comparable: fewer windows than the published run"
                    if not full_windows else
                    "differs from the published control — corpus, windows or "
                    "scoring changed"),
        "note": "if the control is not within 0.01 of 1.0324 the corpus, "
                "windows or scoring differ from a_formats.json and these rows "
                "are not directly comparable; with --limit-windows the check "
                "is skipped rather than reported as a failure",
    }

    worst = max((r["ppl_ratio"] for r in rows), default=None)
    best_by_rate: dict[str, str] = {}
    for name, st in stats_by_format.items():
        key = f"{st['bits_per_weight']:.3f}"
        cur = best_by_rate.get(key)
        mine = max(r["ppl_ratio"] for r in rows if r["format"] == name)
        if cur is None or mine < max(r["ppl_ratio"] for r in rows
                                     if r["format"] == cur):
            best_by_rate[key] = name

    out = {
        "experiment": "wsl_4060_sweep_5bit_optimal",
        "provenance": "SIMULATED",
        "note": ("Real Qwen2.5-0.5B FFN weights, physically overwritten with "
                 "the dequantised codes for each perplexity run; packed_bytes "
                 "measured from a real bitstream whose decoding is checked "
                 "against the encoder. The array that would hold the codes is a "
                 "numpy buffer, hence SIMULATED."),
        "sources": [
            "04_EVIDENCE/phase5/a_formats.json — baseline and the 5.5003 b/w row",
            "06_NEXT/ROADMAP.md step 4 — the open 4.63-5.50 interval",
            "WikiText-2 test, 20 windows per region, context 512, seed 20261113",
        ],
        "config": {
            "model": args.model,
            "preset": args.preset,
            "dtype": dtype_name,
            "dtype_selection": dtype_table,
            "device": device,
            "device_name": (torch.cuda.get_device_name(0)
                            if device == "cuda" else "cpu"),
            "corpus": corpus_info,
            "context": CONTEXT,
            "windows_per_region": WINDOWS_PER_REGION,
            "region2_first_window": REGION2_FIRST_WINDOW,
            "seed": SEED,
            "scoring": "all positions except index 0 of each window",
            "rounding": "round-half-to-even; Lloyd uses nearest centroid",
            "bootstrap": {"n_boot": args.n_boot, "paired": True,
                          "resample": "windows"},
            "warning": None if corpus_info["matches_repo_corpus"] else
            "corpus differs from the published one: ratios are internally "
            "consistent but not directly comparable with a_formats.json",
        },
        "thresholds": {"target": TARGET_RATIO, "bits_budget": BITS_BUDGET},
        "rate_note": (
            "bits_per_weight here is 8 * len(payload) / n_weights over the "
            "payload this encoder actually produces. It is 0.0003 b/w BELOW the "
            "published rates for the same format (4.1250 vs 4.1253, 5.5000 vs "
            "5.5003, 8.5000 vs 8.5002) because the published packer writes a "
            "137-byte per-tensor frame header (72 tensors, documented in "
            "03_REPORTS/10_QUANTIZATION.md §2) and this one does not. The gap is "
            "flat per tensor, not proportional, so it does not change any "
            "verdict; it is recorded here so the two tables are not mixed "
            "without the offset."),
        "formats": {k: format_docs(k) for k in formats},
        "stats": stats_by_format,
        "rows": rows,
        "baseline": {k: {"ppl": v["perplexity"], "nll": v["mean_nll"],
                         "n_tokens": v["n_tokens"],
                         "per_window_mean_nll": v["per_window_mean_nll"]}
                     for k, v in baseline.items()},
        "harness_check": harness_check,
        "summary": {
            "worst_ratio": worst,
            "clears_target_everywhere": all(r["ppl_ratio"] <= TARGET_RATIO
                                            for r in rows) if rows else None,
            "clears_target_ci_upper": all(r["ci95"][1] <= TARGET_RATIO
                                          for r in rows) if rows else None,
            "min_bits_per_weight": min(
                (s["bits_per_weight"] for s in stats_by_format.values()),
                default=None),
            "best_format_at_rate": best_by_rate,
        },
        "elapsed_s": time.time() - t_start,
        "model_fingerprint": model_fingerprint(model, args.model),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }

    out_path = Path(args.out or default_out_name(args.model, args.preset,
                                                 dtype_name, device))
    out_path.write_text(json.dumps(out, indent=2, default=float))
    print(f"\nwrote {out_path}")
    print(f"worst ratio {worst}, clears everywhere "
          f"{out['summary']['clears_target_everywhere']}")
    print("harness check:", harness_check["harness_matches_publication"],
          harness_check["measured_ratio"])
    if args.preset == PRESET_5BIT and "0.5B" in args.model:
        print("copy the file into the repository as "
              "04_EVIDENCE/phase5/wsl_5bit_sweep.json")
    else:
        print("keep this file next to the run that produced it; it is a new "
              "measurement, not a replacement for wsl_5bit_sweep.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
