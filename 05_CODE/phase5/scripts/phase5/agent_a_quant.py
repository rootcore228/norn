"""Phase 5 / Agent A — weight-quantisation format research for Project Norn.

What this file is
-----------------
Seven quantisation formats (A..G) plus diagnostic probes, each implemented as a
real codec:

    encode(w) -> payload bytes          (integer codes packed at their true width,
                                         every scale / min / index / flag inside
                                         the payload)
    decode(payload) -> w_hat            (reads the packed bytes back)

Nothing between those two steps remembers `w`.  That is deliberate: the classic
way to fake a quantisation result is to compute the error on a tensor that was
never actually quantised, or to report "4 bits" while storing fp16 scales that
were never counted.  Here the bits-per-weight number is `8 * len(payload) /
n_weights`, i.e. read off the packed size, and the PPL measurement dequantises
*from the payload* too.

Measurement method (Gate-1, unchanged)
--------------------------------------
The FFN weight tensors (`gate_proj`, `up_proj`, `down_proj`) are physically
overwritten with dequantised values and an unmodified torch forward is run.  No
hooks, no forward() override, no monkeypatching of the matmul.  Originals are
snapshotted (bf16, which is exact for this checkpoint) and restored in a
`finally`.

Run:
    /home/meth/norn/py scripts/phase5/agent_a_quant.py --stage stats
    /home/meth/norn/py scripts/phase5/agent_a_quant.py --stage ppl --formats all
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

HERE = Path(__file__).resolve()
PHASE5 = HERE.parents[2]
PHASE4 = PHASE5.parent / "phase4"
RAW = PHASE5 / "raw_data" / "phase5"
REPORTS = PHASE5 / "reports" / "phase5"
PHASE4_SCRIPTS = PHASE4 / "scripts"

sys.path.insert(0, str(PHASE4_SCRIPTS))

SEED = 20261113
CONTEXT = 512

#: Phase-4 published anchors (6 and 20 windows). Used only for cross-checks and
#: to derive the mixed-precision threshold *before* Phase-5 numbers exist.
PHASE4_RATIO = {
    "int4_g64": 1.164,
    "int4_g32": 1.117,
    "int4_g128": 1.243,
    "int8": 1.002,
}
PHASE4_FP32_PPL_20W = 19.319852919607456


# --------------------------------------------------------------------------- #
# Bit packing — the only place byte layout is decided
# --------------------------------------------------------------------------- #
def pack_fixed(values: np.ndarray, width: int) -> bytes:
    """Pack non-negative integers < 2**width into a big-endian bit stream.

    Values are packed MSB-first, exactly like a hardware shift register filling a
    byte from the top.  The last byte is zero-padded on the right; that padding is
    part of the packed size and is counted in bits-per-weight.
    """
    v = np.ascontiguousarray(values, dtype=np.uint64).ravel()
    if v.size and int(v.max()) >= (1 << width):
        raise ValueError(f"value {int(v.max())} does not fit in {width} bits")
    # The 8/16/32 fast paths exist only to avoid the (n, width) bit matrix. They
    # must emit the SAME byte order as the general path below, which is MSB-first:
    # a big-endian dtype, not the native little-endian one. Getting this wrong is
    # invisible today (no shipped codec uses width 16 or 32 — indices top out at
    # 13 bits for 4864-wide tensors) and would corrupt the first 16-bit index
    # format anyone adds.
    if width == 8:
        return v.astype(np.uint8).tobytes()
    if width == 16:
        return v.astype(">u2").tobytes()
    if width == 32:
        return v.astype(">u4").tobytes()
    shifts = np.arange(width - 1, -1, -1, dtype=np.uint64)
    bits = ((v[:, None] >> shifts) & np.uint64(1)).astype(np.uint8)
    return np.packbits(bits.ravel(), bitorder="big").tobytes()


def unpack_fixed(buf: bytes, width: int, n: int) -> np.ndarray:
    """Inverse of `pack_fixed`.  Returns uint64 values."""
    if width == 8:
        return np.frombuffer(buf, dtype=np.uint8, count=n).astype(np.uint64)
    if width == 16:
        return np.frombuffer(buf, dtype=">u2", count=n).astype(np.uint64)
    if width == 32:
        return np.frombuffer(buf, dtype=">u4", count=n).astype(np.uint64)
    bits = np.unpackbits(np.frombuffer(buf, dtype=np.uint8), bitorder="big")
    if bits.size < n * width:
        raise ValueError(f"buffer too short: {bits.size} bits, need {n * width}")
    b = bits[: n * width].reshape(n, width).astype(np.uint64)
    shifts = np.arange(width - 1, -1, -1, dtype=np.uint64)
    return (b << shifts).sum(axis=1)


def pack_fp16(values: np.ndarray) -> bytes:
    """Pack float64 values as little-endian binary16.

    Binary16 tops out at 65504. A larger value would silently become +inf and
    the format would still "work" while producing infinite weights, so this is
    rejected instead. Real FFN weights are ~1e-2 and nowhere near the limit.
    """
    v = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(v)):
        raise ValueError("cannot store non-finite values as fp16")
    if np.any(np.abs(v) > 65504.0):
        raise ValueError(
            f"fp16 scale overflow: max |value| = {float(np.abs(v).max()):.6g} > 65504"
        )
    return np.ascontiguousarray(v).astype("<f2").tobytes()


def unpack_fp16(buf: bytes, n: int) -> np.ndarray:
    return np.frombuffer(buf, dtype="<f2", count=n).astype(np.float64)


def _fp16(x: np.ndarray) -> np.ndarray:
    """Round float64 values to binary16 and back: the grid the payload can store.

    Every codec chooses its codes against the *stored* scale, so this function
    defines the quantiser's grid. Quantising against the unrounded float64 ideal
    instead makes the encoder target a grid the decoder never uses: the group
    extremes miss the end codes, range is wasted, the measured error is
    understated and clipping becomes structurally invisible.

    Overflow raises here, before a +inf can reach the payload (and before numpy
    emits an "overflow encountered in cast" warning that nothing checks).

    Underflow is *floored*, not allowed to reach zero. A group whose ideal scale
    is below the fp16 subnormal range would otherwise store s=0, and then
    ``w / s`` is inf: the Lloyd codec's argmin over inf returns code 0 for every
    weight and the group decodes to all zeros with no error recorded. Flooring at
    the smallest positive subnormal keeps the grid non-degenerate; the weights in
    such a group are ~1e-38 of the tensor's scale and quantise to zero codes,
    which is a genuine underflow regime rather than a silent division by zero.
    """
    v = np.asarray(x, dtype=np.float64)
    if not np.all(np.isfinite(v)):
        raise ValueError("cannot store non-finite values as fp16")
    with np.errstate(over="ignore", under="ignore"):
        out = v.astype(np.float16)
    if not np.all(np.isfinite(out)):
        raise ValueError(
            f"fp16 scale overflow: max |value| = {float(np.abs(v).max()):.6g} > 65504"
        )
    under = (out == 0) & (v != 0)
    if np.any(under):
        out = np.where(under, np.float16(5.960464477539063e-08), out)
    return out.astype(np.float64)



# --------------------------------------------------------------------------- #
# Payload framing: a self-describing header, then raw segments
# --------------------------------------------------------------------------- #
def _frame(header: dict, segments: Sequence[bytes]) -> bytes:
    h = json.dumps(header, separators=(",", ":")).encode()
    return b"".join([struct.pack("<I", len(h)), h, *segments])


def _unframe(payload: bytes) -> tuple[dict, int]:
    (hlen,) = struct.unpack("<I", payload[:4])
    header = json.loads(payload[4 : 4 + hlen])
    return header, 4 + hlen


def _round_half_even(x: np.ndarray) -> np.ndarray:
    """Explicit RNE. np.rint is RNE; this documents the intent and guards dtype."""
    return np.rint(np.asarray(x, dtype=np.float64))


def _require_finite(w: np.ndarray) -> np.ndarray:
    w = np.asarray(w, dtype=np.float64)
    if not np.all(np.isfinite(w)):
        bad = int((~np.isfinite(w)).sum())
        raise ValueError(f"weight tensor contains {bad} non-finite values; refusing")
    return w


@dataclass
class Encoded:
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


# --------------------------------------------------------------------------- #
# Format A/B/C — uniform symmetric INT4, group g, fp16 scale per group
# --------------------------------------------------------------------------- #
class UniformSymmetric:
    """w ~= s_g * q,  q in [-qmax, qmax] signed two's complement, s_g = fp16(amax_g/qmax).

    Steps:      RNE (round-half-to-even) against the *stored* fp16 scale, so the
                grid used to quantise is the grid the decoder reconstructs from.
    Range:      [-qmax*s_g, +qmax*s_g] ~ [-amax_g, +amax_g].
    Metadata:   one fp16 scale per group of `group` weights (along input dim).
    Clipping:   none, structurally. s_g is derived from the group maximum, so the
                maximum lands on code +-qmax by construction, and reaching code
                qmax+1 would require the fp16 step to come out ~7% low when fp16's
                relative error is 0.05%. `saturated_frac` is therefore exactly 0,
                and is measured rather than assumed so that the claim is testable.
    """

    def __init__(self, name: str, group: int, bits: int = 4) -> None:
        self.name = name
        self.group = group
        self.bits = bits
        self.qmax = (1 << (bits - 1)) - 1

    # -- encoder ---------------------------------------------------------- #
    def encode(self, w: np.ndarray) -> Encoded:
        w = _require_finite(w)
        rows, cols = w.shape
        if cols % self.group:
            raise ValueError(f"{cols} not divisible by group {self.group}")
        g = w.reshape(-1, self.group)
        amax = np.max(np.abs(g), axis=1)
        scale = _fp16(np.where(amax > 0, amax / self.qmax, 1.0))
        q = _round_half_even(g / scale[:, None])
        sat = np.abs(q) > self.qmax
        q = np.clip(q, -self.qmax, self.qmax).astype(np.int64)
        u = (q & (2**self.bits - 1)).astype(np.uint64)  # two's complement

        header = {
            "fmt": self.name,
            "kind": "uniform_symmetric",
            "shape": [rows, cols],
            "group": self.group,
            "bits": self.bits,
            "qmax": self.qmax,
            "rounding": "rne",
            "n_groups": int(g.shape[0]),
        }
        payload = _frame(
            header,
            [pack_fp16(scale), pack_fixed(u.ravel(), self.bits)],
        )
        return Encoded(
            name=self.name,
            payload=payload,
            shape=(rows, cols),
            meta={"saturated_frac": float(sat.mean()),
                  "at_qmax_frac": float((q == self.qmax).mean()),
                  "at_qmin_frac": float((q == -self.qmax).mean())},
        )

    # -- decoder ---------------------------------------------------------- #
    def decode(self, payload: bytes) -> np.ndarray:
        h, off = _unframe(payload)
        rows, cols = h["shape"]
        ng = h["n_groups"]
        nb = (len(payload) - off) - 2 * ng
        scale = unpack_fp16(payload[off : off + 2 * ng], ng)
        off += 2 * ng
        bits = h["bits"]
        u = unpack_fixed(payload[off : off + nb], bits, ng * h["group"]).astype(np.int64)
        sign = np.where(u >= (1 << (bits - 1)), u - (1 << bits), u)
        q = sign.reshape(ng, h["group"])
        w = (q * scale[:, None]).reshape(rows, cols)
        return w.astype(np.float32)


# --------------------------------------------------------------------------- #
# Format D — asymmetric INT4 + zero point, group 32
# --------------------------------------------------------------------------- #
class AsymmetricGroup:
    """w ~= s_g * (q - z_g),  q in [0, 15], z_g in [0, 15] unsigned.

    Steps:      RNE, against the *stored* fp16 scale, never the float64 ideal, so
                the code grid used for quantising is the code grid the decoder
                reconstructs from.
    Range:      [s*(0-z), s*(15-z)]; the group min/max are forced onto codes 0/15,
                so the interval covers the group exactly.
    Metadata:   fp16 scale + 4-bit zero point per group.
    Clipping:   hard clip to [0, 15]; no weight of the group lies outside the grid.
    """

    def __init__(self, name: str = "D_asym_g32", group: int = 32, bits: int = 4) -> None:
        self.name = name
        self.group = group
        self.bits = bits
        self.qmax = (1 << bits) - 1

    def encode(self, w: np.ndarray) -> Encoded:
        w = _require_finite(w)
        rows, cols = w.shape
        if cols % self.group:
            raise ValueError("group must divide the input dimension")
        g = w.reshape(-1, self.group)
        mn = g.min(axis=1)
        mx = g.max(axis=1)
        span = mx - mn
        # Round the step to fp16 *before* choosing codes and zero point: fp16 has
        # ~3 decimal digits, so the stored step can differ from the ideal by
        # ~0.05% and a code chosen against the ideal grid lands off-centre.
        scale = _fp16(np.where(span > 0, span / self.qmax, 1.0))
        zp = np.clip(_round_half_even(-mn / scale), 0, self.qmax).astype(np.int64)
        q = _round_half_even(g / scale[:, None]) + zp[:, None]
        # Pin the extremes so the grid spans the group exactly (the docstring's
        # claim, and what makes the encoding a fixed point of its own decode).
        # A constant group has no span and must not be stretched.
        live = span > 0
        rows_i = np.arange(q.shape[0])[live]
        q[rows_i, np.argmin(g[live], axis=1)] = 0
        q[rows_i, np.argmax(g[live], axis=1)] = self.qmax
        sat = (q < 0) | (q > self.qmax)
        q = np.clip(q, 0, self.qmax).astype(np.int64)
        header = {
            "fmt": self.name,
            "kind": "asymmetric_zp",
            "shape": [rows, cols],
            "group": self.group,
            "bits": self.bits,
            "zp_bits": self.bits,
            "qmax": self.qmax,
            "rounding": "rne",
            "n_groups": int(g.shape[0]),
        }
        payload = _frame(
            header,
            [
                pack_fp16(scale),
                pack_fixed(zp.astype(np.uint64), self.bits),
                pack_fixed(q.ravel().astype(np.uint64), self.bits),
            ],
        )
        return Encoded(
            name=self.name,
            payload=payload,
            shape=(rows, cols),
            meta={
                "saturated_frac": float(sat.mean()),
                "at_qmax_frac": float((q == self.qmax).mean()),
                "at_qmin_frac": float((q == 0).mean()),
            },
        )

    def decode(self, payload: bytes) -> np.ndarray:
        h, off = _unframe(payload)
        rows, cols = h["shape"]
        ng, grp, bits = h["n_groups"], h["group"], h["bits"]
        scale = unpack_fp16(payload[off : off + 2 * ng], ng)
        off += 2 * ng
        zp = unpack_fixed(payload[off : off + (ng * bits + 7) // 8], bits, ng).astype(np.int64)
        off += (ng * bits + 7) // 8
        nb = len(payload) - off
        q = unpack_fixed(payload[off : off + nb], bits, ng * grp).astype(np.int64)
        w = (scale[:, None] * (q.reshape(ng, grp) - zp[:, None])).reshape(rows, cols)
        return w.astype(np.float32)


# --------------------------------------------------------------------------- #
# Format E — 256-weight superblock, 32-weight sub-blocks, 6-bit scale,
#             4-bit minimum, 4-bit weights (asymmetric).  Own design.
# --------------------------------------------------------------------------- #
class Superblock:
    """Own design, described precisely (this is NOT llama.cpp's Q4_K).

    Layout per row of the (out, in) tensor, grouping along the input dimension:

      superblock  = 256 consecutive weights = up to 8 sub-blocks of 32
      sub-block j = asymmetric affine quantiser over codes q in [0, 15]:
                        w ~= shat_j * q + minhat_j

      The device never stores shat_j / minhat_j directly.  Per superblock:
        d      float16   one superblock scale          (16 bits)
        dmin   float16   one superblock min scale      (16 bits)
      Per sub-block:
        s6     6 bits unsigned, shat_j = d * s6               (0..63)
        m6     4 bits unsigned, minhat_j = -dmin * m6          (-15*dmin..0)

    Storing |min| rather than a signed min is free and doubles the minimum's
    resolution: a sub-block's minimum is always <= 0, so a sign bit would be dead
    weight.  (An earlier version stored a signed min with bias 8 and lost ~0.5 dB
    of SQNR to the wasted codes.)

    Encoder (two stages, minimum first):
        effmin_j       = min(min_j, 0)      (sub-block minima are non-positive, so
                                             the 4-bit minimum is stored as an
                                             unsigned *magnitude*; the sign bit
                                             would be dead.  effmin is clamped at 0
                                             so an all-positive sub-block still
                                             works.)
        dmin           = max_j(|effmin_j|) / 15
        m6_j           = clamp(RNE(|effmin_j| / dmin), 0, 15)
        minhat_j       = -dmin * m6_j
        scale_j        = (max_j - minhat_j) / 15       (0 if constant sub-block)
        d              = max_j(scale_j) / 63
        s6_j           = clamp(RNE(scale_j / d) , 0, 63)
        shat_j         = d * s6_j
        q              = clamp(RNE((w - minhat_j) / shat_j), 0, 15)

    Note the ordering that matters: the sub-block scale is chosen for the span that
    *remains* after the minimum has already been quantised, and the codes are then
    chosen against the reconstructed grid (shat_j, minhat_j) -- never against an
    ideal float64 grid.  So the measured error is the error a decoder would have,
    and a weight that falls off the top of the quantised grid is counted as a
    saturation instead of being silently renormalised away.  The extremes of each
    sub-block are pinned to codes 0 and 15 so the encoding is a fixed point.

    Metadata cost: (16+16)/256 + (6+4)/32 = 0.125 + 0.3125 = 0.4375 bits/weight
    on top of 4 bits of code, before byte padding.

    The partial superblock at the end of a row (896 = 3*256 + 128) keeps its full
    d/dmin but only 4 sub-blocks; nothing is padded with fake weights.
    """

    SB = 256
    SUB = 32

    def __init__(self, name: str = "E_superblock", scale_bits: int = 6,
                 min_bits: int = 4, fp16_scales: bool = False) -> None:
        self.name = name
        self.scale_bits = scale_bits
        self.min_bits = min_bits
        self.fp16_scales = fp16_scales

    # -- quantise all rows at once --------------------------------------- #
    def _params(self, w: np.ndarray) -> tuple:
        """Return (q, d, dmin, s6, shat, m6, mhat, clip_hi, clip_lo).

        Two-stage greedy parameterisation, min first:
          1. the sub-block minimum is stored as an unsigned magnitude m6 against a
             per-superblock step dmin (a sub-block min is always <= 0, so a sign
             bit would be dead weight);
          2. the sub-block scale is chosen for the span that *remains* once the
             minimum has been quantised, i.e. it has to cover [mhat_j, max_j] and
             not [min_j, max_j].
        Codes are then chosen against the reconstructed grid (d*s6, mhat), never
        against an ideal float64 grid, so the measured error is the error a decoder
        would actually have.
        """
        rows, cols = w.shape
        n_sub = cols // self.SUB
        n_sb = (n_sub + 7) // 8
        pad = n_sb * 8 - n_sub
        sub = w.reshape(rows, n_sub, self.SUB)
        mn = np.minimum(sub.min(axis=2), 0.0)  # (rows, n_sub)
        mx = sub.max(axis=2)
        span = mx - mn

        smax = (1 << self.scale_bits) - 1
        mmax = (1 << self.min_bits) - 1

        def _group(arr: np.ndarray) -> np.ndarray:
            """(rows, n_sub) -> (rows, n_sb, 8), zero-padded to whole superblocks."""
            if pad:
                arr = np.concatenate([arr, np.zeros((rows, pad))], axis=1)
            return arr.reshape(rows, n_sb, 8)

        sb_of = np.repeat(np.arange(n_sb), 8)[:n_sub]

        # --- stage 1: minimum magnitudes ---------------------------------- #
        # padding is 0 and every real min-magnitude is > 0, so the pad never wins
        # the max that defines the superblock range
        dmin = _group(np.abs(mn)).max(axis=2) / mmax
        dmz = dmin[:, :, None]
        m6 = np.where(dmz > 0,
                      np.clip(_round_half_even(_group(np.abs(mn)) / np.where(dmz > 0, dmz, 1.0)),
                              0, mmax), 0)
        m6 = m6.reshape(rows, n_sb * 8)[:, :n_sub]
        mhat = -dmin[:, sb_of] * m6

        # --- stage 2: scale over what is left ------------------------------ #
        s_ideal = np.where(span > 0, (mx - mhat) / 15.0, 0.0)
        if self.fp16_scales:
            # the sub-scale goes straight to fp16 and there is no superblock step:
            # quantise against the value that will actually be stored
            d = np.zeros((rows, n_sb))
            s6 = np.zeros((rows, n_sub), dtype=np.int64)
            shat = _fp16(s_ideal)
        else:
            d = _group(s_ideal).max(axis=2) / smax
            dz = d[:, :, None]
            s6 = np.where(dz > 0,
                          np.clip(_round_half_even(_group(s_ideal) / np.where(dz > 0, dz, 1.0)),
                                  0, smax), 0)
            s6 = s6.reshape(rows, n_sb * 8)[:, :n_sub].astype(np.int64)
            shat = d[:, sb_of] * s6

        # --- codes, on the reconstructed grid ----------------------------- #
        step = np.where(shat > 0, shat, 1.0)[:, :, None]
        q_raw = _round_half_even((sub - mhat[:, :, None]) / step)
        # A weight outside [0,15] on *this* grid is genuinely unrepresentable: the
        # quantised sub-scale may round down, so the top of the sub-block can fall
        # off the grid and those weights saturate. Measured, not assumed away.
        clip_hi = int((q_raw > 15).sum())
        clip_lo = int((q_raw < 0).sum())
        q = np.clip(q_raw, 0, 15)

        # Pin the sub-block minimum to code 0 and its maximum to code 15, so the grid
        # spans the sub-block by construction. Without this the decoded sub-block's own
        # min and max are quantised statistics that differ from the original ones, and
        # the encoding is not a fixed point of its own decode -- which is the signature
        # of an encoder and decoder disagreeing about the grid. It also wastes a whole
        # level whenever the top of a sub-block lands on code 14.
        live = (span > 0)[:, :, None]
        i_min = np.argmin(sub, axis=2)[:, :, None]
        i_max = np.argmax(sub, axis=2)[:, :, None]
        np.put_along_axis(q, i_min, np.where(live, 0.0, q[:, :, :1]), axis=2)
        np.put_along_axis(q, i_max, np.where(live, 15.0, q[:, :, :1]), axis=2)
        return (q.astype(np.int64), d, dmin, s6, shat, m6, mhat, clip_hi, clip_lo)

    def encode(self, w: np.ndarray) -> Encoded:
        w = _require_finite(w)
        rows, cols = w.shape
        if cols % self.SUB:
            raise ValueError("sub-block must divide the input dimension")
        q, d, dmin, s6, shat, m6, mhat, clip_hi, clip_lo = self._params(w)
        n_sub_row = cols // self.SUB
        n_sb_row = (n_sub_row + 7) // 8
        n_sub = rows * n_sub_row      # total sub-blocks in the tensor
        n_sb = rows * n_sb_row        # total superblocks in the tensor
        n = rows * cols

        header = {
            "fmt": self.name,
            "kind": "superblock_asym_fp16scales" if self.fp16_scales else "superblock_asym",
            "shape": [rows, cols],
            "superblock": self.SB,
            "subblock": self.SUB,
            "scale_bits": 0 if self.fp16_scales else self.scale_bits,
            "min_bits": self.min_bits,
            "rounding": "rne",
            "n_sub": int(n_sub),
            "n_sb": int(n_sb),
        }
        if self.fp16_scales:
            # No superblock step: when the sub-scale is stored directly in fp16 the
            # decoder never uses `d`, so storing it would be dead metadata and would
            # overstate this ablation's true size.
            segs = [pack_fp16(dmin),
                    pack_fp16(shat.reshape(rows * n_sub_row)),
                    pack_fixed(m6.astype(np.uint64), self.min_bits),
                    pack_fixed(q.astype(np.uint64), 4)]
        else:
            segs = [pack_fp16(d), pack_fp16(dmin),
                    pack_fixed(s6.astype(np.uint64), self.scale_bits),
                    pack_fixed(m6.astype(np.uint64), self.min_bits),
                    pack_fixed(q.astype(np.uint64), 4)]
        payload = _frame(header, segs)
        return Encoded(
            name=self.name,
            payload=payload,
            shape=(rows, cols),
            meta={
                # saturation is a weight outside the *reconstructed* interval, which is
                # possible here because the 6-bit sub-scale and 4-bit sub-minimum are
                # themselves quantised; the code histogram is a separate quantity
                "saturated_frac": (clip_hi + clip_lo) / n,
                "at_qmax_frac": float((q == 15).mean()),
                "at_qmin_frac": float((q == 0).mean()),
            },
        )

    def decode(self, payload: bytes) -> np.ndarray:
        h, off = _unframe(payload)
        rows, cols = h["shape"]
        n_sub, n_sb = h["n_sub"], h["n_sb"]
        sb = h["scale_bits"]
        if sb:
            # `d` is only present when there is a quantised superblock step
            d = unpack_fp16(payload[off : off + 2 * n_sb], n_sb)
            off += 2 * n_sb
        else:
            d = None
        dmin = unpack_fp16(payload[off : off + 2 * n_sb], n_sb)
        off += 2 * n_sb
        if sb:
            nbytes = (n_sub * sb + 7) // 8
            s6 = unpack_fixed(payload[off : off + nbytes], sb, n_sub).astype(np.float64)
            off += nbytes
        else:
            s6 = unpack_fp16(payload[off : off + 2 * n_sub], n_sub)
            off += 2 * n_sub
        mb = h["min_bits"]
        nbytes = (n_sub * mb + 7) // 8
        m6 = unpack_fixed(payload[off : off + nbytes], mb, n_sub).astype(np.float64)
        off += nbytes
        q = unpack_fixed(payload[off:], 4, rows * cols).astype(np.float64)

        n_per_row = cols // self.SUB
        n_sb_row = (n_per_row + 7) // 8
        sb_index = np.concatenate(
            [np.repeat(np.arange(n_sb_row), 8)[:n_per_row] + r * n_sb_row for r in range(rows)]
        )
        shat = s6 if d is None else d[sb_index] * s6
        minhat = -dmin[sb_index] * m6
        sub_scale = np.repeat(shat, self.SUB)
        sub_min = np.repeat(minhat, self.SUB)
        return (q * sub_scale + sub_min).reshape(rows, cols).astype(np.float32)


# --------------------------------------------------------------------------- #
# Format F — mixed INT4 / INT8 per 32-weight block, error-driven flag
# --------------------------------------------------------------------------- #
class MixedBlock:
    """Per 32-weight block: INT4 if its INT4 relative RMS error <= tau, else INT8.

    Both branches are symmetric per-block with an fp16 block scale.  The decision
    is stored as one flag bit per block (a bitmap), not inferred at decode time --
    the decoder cannot reconstruct it from the data.

    tau is fixed a priori (see `derive_tau`): it is derived from Phase-4's own
    INT4-vs-group-size curve before any Phase-5 perplexity is measured.

    Cost is brutal and worth stating: an INT8 block costs 4 extra bits/weight on
    that block, while the all-INT4 group-32 base already sits at 4.52 b/w.  So F
    can only respect a 4.5 b/w budget by promoting *no* blocks at all.  The
    `hi_bits=6` variant (`F_mixed_int46`) exists to test the same idea with a
    +2-bit escape; it is an addition to the brief, labelled as such.
    """

    def __init__(self, name: str = "F_mixed_block", block: int = 32, tau: float = 0.05,
                 hi_bits: int = 8) -> None:
        self.name = name
        self.block = block
        self.tau = tau
        self.hi_bits = hi_bits

    def _block_codes(self, b: np.ndarray, bits: int) -> tuple[np.ndarray, np.ndarray, int]:
        qmax = (1 << (bits - 1)) - 1
        amax = np.max(np.abs(b), axis=1)
        # quantise against the fp16 value that will actually be stored: the block
        # scale is fp16 in the payload, so the float64 ideal is not the decoder's grid
        scale = _fp16(np.where(amax > 0, amax / qmax, 1.0))
        raw = _round_half_even(b / scale[:, None])
        n_sat = int(np.sum(np.abs(raw) > qmax))
        q = np.clip(raw, -qmax, qmax).astype(np.int64)
        return q, scale, n_sat

    def encode(self, w: np.ndarray) -> Encoded:
        w = _require_finite(w)
        rows, cols = w.shape
        if cols % self.block:
            raise ValueError("block must divide the input dimension")
        b = w.reshape(-1, self.block)
        q4, s4, sat4 = self._block_codes(b, 4)
        rec4 = q4 * s4[:, None]
        nrmse = np.sqrt(np.sum((rec4 - b) ** 2, axis=1) / np.maximum(np.sum(b**2, axis=1), 1e-300))
        is8 = nrmse > self.tau
        q8, s8, sat8 = self._block_codes(b, self.hi_bits)
        n4 = int((~is8).sum())
        n8 = int(is8.sum())
        # store per-block scale (fp16) + codes at their own width
        scale = np.where(is8, s8, s4)
        codes4 = q4[~is8].ravel()
        codes8 = q8[is8].ravel()
        header = {
            "fmt": self.name,
            "kind": "mixed_int4_int8",
            "shape": [rows, cols],
            "block": self.block,
            "tau": self.tau,
            "hi_bits": self.hi_bits,
            "rounding": "rne",
            "n_blocks": int(b.shape[0]),
            "n_int4_blocks": n4,
            "n_int8_blocks": n8,
        }
        payload = _frame(
            header,
            [
                pack_fp16(scale),
                pack_fixed(is8.astype(np.uint64), 1),
                pack_fixed(((codes4.astype(np.int64)) & 0xF).astype(np.uint64), 4),
                pack_fixed(((codes8.astype(np.int64)) & ((1 << self.hi_bits) - 1)).astype(np.uint64),
                           self.hi_bits),
            ],
        )
        n = rows * cols
        qmax4 = 7
        qmax8 = (1 << (self.hi_bits - 1)) - 1
        # Count the top/bottom code over the codes that were *stored*, not over the
        # 4-bit coding of every block: when a block is promoted to the 8-bit escape,
        # its 4-bit codes are discarded, so including them would report the histogram
        # of a coding nobody will ever decode.  This matters here rather than in
        # principle -- F_mixed_block promotes 100% of its blocks, so the discarded
        # coding is the only one that exists.
        at_top = (int((q4[~is8] == qmax4).sum()) + int((q8[is8] == qmax8).sum()))
        at_bot = (int((q4[~is8] == -qmax4).sum()) + int((q8[is8] == -qmax8).sum()))
        return Encoded(
            name=self.name,
            payload=payload,
            shape=(rows, cols),
            meta={
                "int8_block_frac": n8 / (n4 + n8),
                # saturation is clamping, and is only possible for the 4-bit blocks
                # (the 8-bit escape has 127 levels against a block max of ~3.6 rms, so
                # it cannot clamp).  Landing exactly on +-7 is *not* saturation: one
                # weight per block is the block max by construction.
                "saturated_frac": sat4 / max(n4 * self.block, 1),
                "at_qmax_frac": at_top / n,
                "at_qmin_frac": at_bot / n,
            },
        )

    def decode(self, payload: bytes) -> np.ndarray:
        h, off = _unframe(payload)
        rows, cols = h["shape"]
        nb = h["n_blocks"]
        blk = h["block"]
        scale = unpack_fp16(payload[off : off + 2 * nb], nb)
        off += 2 * nb
        nbytes = (nb + 7) // 8
        is8 = unpack_fixed(payload[off : off + nbytes], 1, nb).astype(bool)
        off += nbytes
        n4 = nb - int(is8.sum())
        n8 = int(is8.sum())
        c4 = unpack_fixed(payload[off : off + (n4 * blk * 4 + 7) // 8], 4, n4 * blk).astype(np.int64)
        off += (n4 * blk * 4 + 7) // 8
        hb = h["hi_bits"]
        c8 = unpack_fixed(payload[off:], hb, n8 * blk).astype(np.int64)
        q = np.zeros((nb, blk), dtype=np.int64)
        q[~is8] = np.where(c4 >= 8, c4 - 16, c4).reshape(-1, blk)
        q[is8] = np.where(c8 >= (1 << (hb - 1)), c8 - (1 << hb), c8).reshape(-1, blk)
        return (q * scale[:, None]).reshape(rows, cols).astype(np.float32)


# --------------------------------------------------------------------------- #
# Format G — INT4 body + k per-row INT8 outliers, explicit indices
# --------------------------------------------------------------------------- #
class OutlierAware:
    """Body: uniform symmetric INT4, group `group` (default 32), per-group fp16 scale.
    Outliers: the k largest-|w| weights *per output row*, stored as int8 with a
    per-row fp16 scale, plus an explicit unsigned index per outlier.

    The body quantiser masks the outliers out first, so an outlier does not
    inflate its group's amax (that is the whole point).

    Index width = ceil(log2(in_features)); for 896 that is 10 bits, for 4864, 13.
    Overhead per row = 16 (fp16 outlier scale) + k * (index_bits + 8).
    """

    def __init__(self, name: str, k: int, group: int = 32) -> None:
        self.name = name
        self.k = k
        self.group = group

    def encode(self, w: np.ndarray) -> Encoded:
        w = _require_finite(w)
        rows, cols = w.shape
        if cols % self.group:
            raise ValueError("group must divide the input dimension")
        if not (0 <= self.k < cols):
            raise ValueError("k out of range")
        idx_bits = max(1, int(math.ceil(math.log2(cols))))

        idx = np.zeros((rows, self.k), dtype=np.int64)
        oval = np.zeros((rows, self.k), dtype=np.float64)
        orow_scale = np.zeros(rows, dtype=np.float64)
        wm = w.copy()
        for r in range(rows):
            if self.k:
                order = np.argpartition(-np.abs(w[r]), self.k - 1)[: self.k]
                order = order[np.argsort(-np.abs(w[r])[order])]
                idx[r] = order
                oval[r] = w[r, order]
                amax = np.max(np.abs(oval[r]))
                orow_scale[r] = amax / 127.0 if amax > 0 else 1.0
                wm[r, order] = 0.0

        g = wm.reshape(-1, self.group)
        amax = np.max(np.abs(g), axis=1)
        # quantise against the stored fp16 scale, and quantise the outlier scale the same
        # way, so encoder and decoder work from one grid
        scale = _fp16(np.where(amax > 0, amax / 7.0, 1.0))
        orow_scale = _fp16(np.where(orow_scale > 0, orow_scale, 1.0))
        q_raw = _round_half_even(g / scale[:, None])
        sat = np.abs(q_raw) > 7
        q = np.clip(q_raw, -7, 7).astype(np.int64)
        q8 = np.clip(_round_half_even(oval / orow_scale[:, None]), -127, 127).astype(np.int64)

        header = {
            "fmt": self.name,
            "kind": "outlier_aware_int4_int8",
            "shape": [rows, cols],
            "group": self.group,
            "k": self.k,
            "index_bits": idx_bits,
            "rounding": "rne",
            "n_groups": int(g.shape[0]),
        }
        payload = _frame(
            header,
            [
                pack_fp16(scale),
                pack_fixed((q.ravel() & 0xF).astype(np.uint64), 4),
                pack_fp16(orow_scale),
                pack_fixed(idx.astype(np.uint64).ravel(), idx_bits),
                pack_fixed((q8.ravel() & 0xFF).astype(np.uint64), 8),
            ],
        )
        n = rows * cols
        return Encoded(
            name=self.name,
            payload=payload,
            shape=(rows, cols),
            meta={
                "outlier_index_bits": idx_bits,
                # the body is clamped when a non-outlier weight exceeds 7 codes; the
                # stored outliers are exact to their int8 grid, so they never clamp
                "saturated_frac": float(sat.mean()),
                "at_qmax_frac": float((q == 7).mean()),
                "at_qmin_frac": float((q == -7).mean()),
            },
        )

    def decode(self, payload: bytes) -> np.ndarray:
        h, off = _unframe(payload)
        rows, cols = h["shape"]
        ng, grp, k, ib = h["n_groups"], h["group"], h["k"], h["index_bits"]
        scale = unpack_fp16(payload[off : off + 2 * ng], ng)
        off += 2 * ng
        nbytes = (rows * cols * 4 + 7) // 8
        c = unpack_fixed(payload[off : off + nbytes], 4, rows * cols).astype(np.int64)
        off += nbytes
        q = np.where(c >= 8, c - 16, c)
        w = (q.reshape(ng, grp) * scale[:, None]).reshape(rows, cols)
        orow = unpack_fp16(payload[off : off + 2 * rows], rows)
        off += 2 * rows
        if k:
            nbytes = (rows * k * ib + 7) // 8
            idx = unpack_fixed(payload[off : off + nbytes], ib, rows * k).astype(np.int64)
            off += nbytes
            nbytes = (rows * k * 8 + 7) // 8
            c8 = unpack_fixed(payload[off : off + nbytes], 8, rows * k).astype(np.int64)
            q8 = np.where(c8 >= 128, c8 - 256, c8).astype(np.float64)
            ov = (q8 * np.repeat(orow, k)).reshape(rows, k)
            w[np.repeat(np.arange(rows), k), idx.ravel()] = ov.ravel()
        return w.astype(np.float32)


# --------------------------------------------------------------------------- #
# Probe P — non-uniform 4-bit (Lloyd-Max codebook), group 32
# --------------------------------------------------------------------------- #
class LloydGroup:
    """16-level non-uniform scalar quantiser with a *global, shared* codebook.

    Purpose: separate two hypotheses that Phase 4 could not distinguish.
      H1 "uniformity is the problem"  -> a non-uniform codebook should close the gap
      H2 "4 bits is the problem"      -> the codebook changes almost nothing

    The codebook is the Lloyd-Max optimum for N(0,1) on [-4, 4], computed here
    deterministically; per group the scale is s = amax/c_max so that the observed
    maximum lands on the outermost centroid (scaling to amax/4 instead wastes 30%
    of the range, because c_max = 2.738, not 4 -- that mistake made an early
    version of this probe look worse than uniform).  Metadata: fp16 scale per
    group; the 16 fp16 centroids are stored once in the payload header (32 bytes
    total, counted per tensor, which is pessimistic by design).
    """

    LEVELS = 16
    CLIP = 4.0

    def __init__(self, name: str = "P_lloyd_g32", group: int = 32) -> None:
        self.name = name
        self.group = group
        self.centroids = self._codebook()

    @classmethod
    def _codebook(cls) -> np.ndarray:
        # Lloyd-Max on a dense Gaussian grid, deterministic, 100 iterations.
        x = np.linspace(-cls.CLIP, cls.CLIP, 20001)
        p = np.exp(-0.5 * x**2)
        c = np.linspace(-cls.CLIP, cls.CLIP, cls.LEVELS)
        for _ in range(100):
            edges = np.convolve(c, [0.5, 0.5], mode="valid")
            assign = np.searchsorted(edges, x)
            wake = p * x
            num = np.bincount(assign, weights=wake, minlength=cls.LEVELS)
            den = np.bincount(assign, weights=p, minlength=cls.LEVELS)
            c = np.where(den > 0, num / np.maximum(den, 1e-300), c)
        return c

    def encode(self, w: np.ndarray) -> Encoded:
        w = _require_finite(w)
        rows, cols = w.shape
        if cols % self.group:
            raise ValueError("group must divide the input dimension")
        g = w.reshape(-1, self.group)
        amax = np.max(np.abs(g), axis=1)
        scale = _fp16(np.where(amax > 0, amax / float(self.centroids.max()), 1.0))
        q = np.empty(g.shape, dtype=np.int64)
        # nearest centroid (RNE semantics do not apply to a non-uniform grid:
        # nearest-neighbour is the minimum-distortion decision, stated in the report).
        # Chunked so the (n_groups, group, 16) distance array stays small.
        step = max(1, 200_000 // self.group)
        for i in range(0, g.shape[0], step):
            x = g[i : i + step] / scale[i : i + step, None]
            q[i : i + step] = np.abs(
                x[:, :, None] - self.centroids[None, None, :]
            ).argmin(axis=2)
        header = {
            "fmt": self.name,
            "kind": "lloyd_global_codebook",
            "shape": [rows, cols],
            "group": self.group,
            "bits": 4,
            "rounding": "nearest_centroid",
            "n_groups": int(g.shape[0]),
        }
        payload = _frame(
            header,
            [
                pack_fp16(self.centroids),
                pack_fp16(scale),
                pack_fixed(q.ravel().astype(np.uint64), 4),
            ],
        )
        return Encoded(name=self.name, payload=payload, shape=(rows, cols),
                       meta={
                           # A nearest-centroid quantiser cannot clamp: argmin over a
                           # fixed codebook always returns an in-range index, so every
                           # input maps to some centroid and nothing is saturated.  The
                           # code histogram is still informative (it shows how the
                           # levels are used), but it is not clipping and must not be
                           # reported as such.
                           "saturated_frac": 0.0,
                           "at_qmax_frac": float((q == self.LEVELS - 1).mean()),
                           "at_qmin_frac": float((q == 0).mean()),
                       })

    def decode(self, payload: bytes) -> np.ndarray:
        h, off = _unframe(payload)
        rows, cols = h["shape"]
        ng, grp = h["n_groups"], h["group"]
        cent = unpack_fp16(payload[off : off + 32], 16)
        off += 32
        scale = unpack_fp16(payload[off : off + 2 * ng], ng)
        off += 2 * ng
        q = unpack_fixed(payload[off:], 4, ng * grp).astype(np.int64)
        w = (cent[q] * np.repeat(scale, grp)).reshape(rows, cols)
        return w.astype(np.float32)


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #
def build_formats(which: Iterable[str] | None = None, tau: float = 0.05) -> list:
    reg = {
        "A_uniform_g128": UniformSymmetric("A_uniform_g128", 128, 4),
        "B_uniform_g64": UniformSymmetric("B_uniform_g64", 64, 4),
        "C_uniform_g32": UniformSymmetric("C_uniform_g32", 32, 4),
        "D_asym_g32": AsymmetricGroup("D_asym_g32", 32, 4),
        "E_superblock": Superblock("E_superblock"),
        "E2_superblock_fp16scale": Superblock("E2_superblock_fp16scale", fp16_scales=True),
        "F_mixed_block": MixedBlock("F_mixed_block", 32, tau),
        # Addition to the brief: the same mixed-precision idea with a +2-bit escape
        # instead of +4, so that some blocks can be promoted inside 4.5 b/w.
        "F_mixed_int46": MixedBlock("F_mixed_int46", 32, tau, hi_bits=6),
        "G_outlier_k1": OutlierAware("G_outlier_k1", 1),
        "G_outlier_k2": OutlierAware("G_outlier_k2", 2),
        "G_outlier_k4": OutlierAware("G_outlier_k4", 4),
        "G_outlier_k8": OutlierAware("G_outlier_k8", 8),
        "P_uniform_g16": UniformSymmetric("P_uniform_g16", 16, 4),
        "P_uniform_g8": UniformSymmetric("P_uniform_g8", 8, 4),
        "P_int8_g32": UniformSymmetric("P_int8_g32", 32, 8),
        # 5- and 6-bit probes: the brief asks where the 1.05 crossing actually is,
        # not merely that 4.5 b/w misses it. Uniform-symmetric with a per-32 fp16
        # scale is the cheapest honest way to walk the rate axis (4.5 -> 5.0 -> 6.0)
        # without confounding the comparison with a change of codebook shape.
        "P_uniform_g32_i5": UniformSymmetric("P_uniform_g32_i5", 32, 5),
        "P_uniform_g32_i6": UniformSymmetric("P_uniform_g32_i6", 32, 6),
        "P_lloyd_g32": LloydGroup("P_lloyd_g32", 32),
    }
    if which is None:
        return list(reg.values())
    out = []
    for key in which:
        if key not in reg:
            raise SystemExit(f"unknown format {key!r}; have {sorted(reg)}")
        out.append(reg[key])
    return out


ALL_FORMAT_NAMES = [
    "A_uniform_g128", "B_uniform_g64", "C_uniform_g32", "D_asym_g32",
    "E_superblock", "E2_superblock_fp16scale", "F_mixed_block", "F_mixed_int46",
    "G_outlier_k1", "G_outlier_k2", "G_outlier_k4", "G_outlier_k8",
    "P_uniform_g16", "P_uniform_g8", "P_int8_g32", "P_uniform_g32_i5",
    "P_uniform_g32_i6", "P_lloyd_g32",
]

DEFAULT_FORMATS = [
    # order matters: results are flushed as they land, so the formats that decide
    # the verdict are scored first and the table degrades gracefully if the run is
    # interrupted.
    "A_uniform_g128", "B_uniform_g64", "C_uniform_g32", "D_asym_g32",
    "E_superblock", "G_outlier_k1", "G_outlier_k2", "G_outlier_k4", "G_outlier_k8",
    "P_uniform_g32_i5", "P_uniform_g32_i6",
    "E2_superblock_fp16scale", "F_mixed_int46", "F_mixed_block",
    "P_lloyd_g32", "P_uniform_g16", "P_uniform_g8", "P_int8_g32",
]

#: Human-readable spec, quoted verbatim into the report so the prose cannot drift
#: away from the code.
FORMAT_SPECS = {
    "A_uniform_g128": dict(
        description="uniform symmetric INT4, one fp16 scale per 128 weights along the input dim",
        rounding="RNE", signed="4-bit two's complement, q in [-7,+7]",
        reconstruction="w_hat = s_g * q, with s_g stored as fp16",
        representable_range="[-7*s_g, +7*s_g]: within one fp16 ulp of [-amax_g, +amax_g]",
        metadata="16-bit fp16 scale / 128 weights = 0.125 b/w",
    ),
    "B_uniform_g64": dict(
        description="uniform symmetric INT4, one fp16 scale per 64 weights",
        rounding="RNE", signed="4-bit two's complement, q in [-7,+7]",
        reconstruction="w_hat = s_g * q, with s_g stored as fp16",
        representable_range="[-7*s_g, +7*s_g]: within one fp16 ulp of [-amax_g, +amax_g]",
        metadata="16-bit fp16 scale / 64 weights = 0.25 b/w",
    ),
    "C_uniform_g32": dict(
        description="uniform symmetric INT4, one fp16 scale per 32 weights",
        rounding="RNE", signed="4-bit two's complement, q in [-7,+7]",
        reconstruction="w_hat = s_g * q, with s_g stored as fp16",
        representable_range="[-7*s_g, +7*s_g]: within one fp16 ulp of [-amax_g, +amax_g]",
        metadata="16-bit fp16 scale / 32 weights = 0.5 b/w",
    ),
    "D_asym_g32": dict(
        description="asymmetric INT4 with zero point, one fp16 scale + 4-bit zp per 32 weights",
        rounding="RNE against the stored fp16 scale; group min/max pinned to codes 0/15",
        signed="unsigned q in [0,15], zp in [0,15]",
        reconstruction="w_hat = s_g * (q - z_g)",
        representable_range="[min_g, max_g], step (max_g-min_g)/15 rounded to fp16",
        metadata="16-bit scale + 4-bit zp per 32 weights = 0.625 b/w",
    ),
    "E_superblock": dict(
        description="256-weight superblock; 32-weight sub-blocks; 6-bit sub-scale, 4-bit "
                    "sub-minimum, both relative to per-superblock fp16 d/dmin; 4-bit codes",
        rounding="RNE",
        signed="unsigned q in [0,15] with per-sub-block affine min; min stored as an "
               "unsigned magnitude (a sub-block min is always <= 0, so a sign bit is dead)",
        reconstruction="w_hat = (d*s6_j)*q - dmin*m6_j",
        representable_range="per sub-block: [-dmin*m6_j, -dmin*m6_j + 15*d*s6_j]",
        metadata="(16+16)/256 + (6+4)/32 = 0.4375 b/w (+ byte padding)",
    ),
    "E2_superblock_fp16scale": dict(
        description="ablation of E with the 6-bit sub-scale replaced by fp16 (isolates the "
                    "cost of quantising the sub-scale)",
        rounding="RNE against the stored fp16 sub-scale and the reconstructed minimum",
        signed="unsigned q in [0,15] with per-sub-block affine minimum",
        reconstruction="w_hat = shat_j*q + minhat_j, with shat_j stored as fp16 and "
                       "minhat_j = -dmin*m6_j",
        representable_range="per sub-block: [minhat_j, minhat_j + 15*shat_j]",
        metadata="16/256 (dmin) + 16/32 (fp16 sub-scale) + 4/32 (m6) = 0.6875 b/w",
    ),
    "F_mixed_block": dict(
        description="per 32-weight block, INT4 if the block's INT4 relative RMS error <= tau, "
                    "else INT8; one fp16 scale per block; 1 flag bit per block",
        rounding="RNE", signed="4-bit or 8-bit two's complement per block",
        reconstruction="w_hat = s_b * q",
        representable_range="[-amax_b, +amax_b] with 7 or 127 levels",
        metadata="16-bit scale + 1-bit flag per 32 weights = 0.53125 b/w (plus INT8 blocks)",
    ),
    "F_mixed_int46": dict(
        description="ablation, not in the brief: F_mixed_block with a 6-bit INT4 escape "
                    "instead of 8-bit, so a promoted block costs 2 extra bits/weight "
                    "rather than 4 and the 4.5 b/w budget can admit some blocks",
        rounding="RNE", signed="4-bit or 6-bit two's complement per block",
        reconstruction="w_hat = s_b * q",
        representable_range="[-amax_b, +amax_b] with 7 or 31 levels",
        metadata="16-bit scale + 1-bit flag per 32 weights = 0.53125 b/w (plus 6-bit blocks)",
    ),
    "G_outlier_k*": dict(
        description="INT4 body, group 32, symmetric; the k largest-|w| weights per output row "
                    "are removed from the body, stored as int8 with a per-row fp16 scale and "
                    "an explicit index",
        rounding="RNE", signed="4-bit two's complement body, signed int8 outliers",
        reconstruction="w_hat = s_g*q for body positions; s8_row*q8 at the k stored indices",
        representable_range="body [-7*s_g, +7*s_g]; outliers [-127*s8_row, +127*s8_row], "
                            "where s8_row = (largest stored outlier in that row)/127",
        metadata="0.5 b/w body scale + 16/row (outlier scale) + "
                 "k*(index_bits+8)/row (index + int8 value)",
    ),
    "P_uniform_g16": dict(
        description="probe: uniform symmetric INT4, group 16 (changes grouping at fixed "
                    "4-bit codes; locates the 1.05 crossing along the grouping axis)",
        rounding="RNE", signed="4-bit two's complement, q in [-7,+7]",
        reconstruction="w_hat = s_g * q, with s_g stored as fp16",
        representable_range="[-7*s_g, +7*s_g]: within one fp16 ulp of [-amax_g, +amax_g]",
        metadata="16-bit fp16 scale / 16 weights = 1.0 b/w"),
    "P_uniform_g8": dict(
        description="probe: uniform symmetric INT4, group 8 (changes grouping at fixed "
                    "4-bit codes; locates the 1.05 crossing along the grouping axis)",
        rounding="RNE", signed="4-bit two's complement, q in [-7,+7]",
        reconstruction="w_hat = s_g * q, with s_g stored as fp16",
        representable_range="[-7*s_g, +7*s_g]: within one fp16 ulp of [-amax_g, +amax_g]",
        metadata="16-bit fp16 scale / 8 weights = 2.0 b/w"),
    "P_int8_g32": dict(
        description="probe: uniform symmetric INT8, group 32 (reference point; isolates "
                    "code width at the finest grouping that stays near the 4-bit budget)",
        rounding="RNE", signed="8-bit two's complement, q in [-127,+127]",
        reconstruction="w_hat = s_g * q, with s_g stored as fp16",
        representable_range="[-127*s_g, +127*s_g]: within one fp16 ulp of [-amax_g, +amax_g]",
        metadata="16-bit fp16 scale / 32 weights = 0.5 b/w"),
    "P_uniform_g32_i5": dict(
        description="probe: uniform symmetric INT5, group 32 (walks the rate axis to "
                    "locate the 1.05 crossing; not a candidate format)",
        rounding="RNE", signed="5-bit two's complement, q in [-15,+15]",
        reconstruction="w_hat = s_g * q", representable_range="[-15*s_g, +15*s_g]",
        metadata="16-bit scale / 32 weights = 0.5 b/w"),
    "P_uniform_g32_i6": dict(
        description="probe: uniform symmetric INT6, group 32 (walks the rate axis to "
                    "locate the 1.05 crossing; not a candidate format)",
        rounding="RNE", signed="6-bit two's complement, q in [-31,+31]",
        reconstruction="w_hat = s_g * q", representable_range="[-31*s_g, +31*s_g]",
        metadata="16-bit scale / 32 weights = 0.5 b/w"),
    "P_lloyd_g32": dict(description="probe: 16-level non-uniform Lloyd-Max codebook (global, shared), "
                                    "fp16 scale per 32 weights",
                        rounding="nearest centroid", signed="4-bit code into a signed codebook",
                        reconstruction="w_hat = centroid[q] * s_g, s_g = amax_g / max(centroid)",
                        representable_range="[-amax_g, +amax_g]: the outermost centroid is "
                                            "2.738, so the per-group scale is amax_g/2.738 "
                                            "rather than amax_g/4",
                        metadata="16/32 b/w + 32 bytes codebook per tensor"),
}

#: The spec for a format name, resolving the ``G_outlier_k*`` family key.
#: Kept as a function because a ``dict.get`` with a fallback silently gave
#: ``F_mixed_int46`` the outlier-aware description in an earlier version.
def spec_for(name: str) -> dict:
    if name in FORMAT_SPECS:
        return FORMAT_SPECS[name]
    if name.startswith("G_outlier_k"):
        return FORMAT_SPECS["G_outlier_k*"]
    raise KeyError(f"no published spec for format {name!r}")


# --------------------------------------------------------------------------- #
# Model plumbing
# --------------------------------------------------------------------------- #
def _import_common():
    import common  # noqa: F401  (Phase-4 frozen shared module)

    return common


FFN_SHORT = ("gate_proj", "up_proj", "down_proj")


def ffn_modules(model) -> list[tuple[str, object]]:
    out = []
    for name, mod in model.named_modules():
        if name.rsplit(".", 1)[-1] in FFN_SHORT and hasattr(mod, "weight"):
            out.append((name, mod))
    return out


class QuantizedFFN:
    """Context manager: overwrite FFN weights with the dequantised payload.

    The dequantised tensor is produced by `fmt.decode(encoded.payload)`, so what
    the forward pass sees is exactly what the packed file would give back.
    Restores the original tensors in a `finally`.
    """

    def __init__(self, model, fmt, bpp_expected: float | None = None, collect: bool = False,
                 payloads: dict[str, bytes] | None = None):
        self.model = model
        self.fmt = fmt
        self.bpp_expected = bpp_expected
        self.collect = collect
        self.payloads = payloads or {}
        self.saved: dict[str, object] = {}
        self.modules: dict[str, object] = {}
        self.per_module: list[dict] = []
        self.bpp_measured = 0.0
        self.n_weights = 0
        self.bytes_total = 0
        self.err2 = 0.0
        self.ref2 = 0.0
        self.sat = 0.0
        self.at_max = 0.0

    def __enter__(self):
        try:
            tot_b = tot_n = 0
            for name, mod in ffn_modules(self.model):
                orig = mod.weight.data
                # Keep a *reference* to the original tensor, not a clone: rebinding
                # `mod.weight.data` swaps the Parameter's storage and leaves `orig`
                # owning the original bytes, so the reference is already enough to
                # restore it exactly.  A clone would duplicate 1.26 GB of FFN
                # weights for the whole context, which is what made a two-region
                # run get OOM-killed on this 13.8 GB box.
                self.saved[name] = orig
                self.modules[name] = mod
                w = orig.float().to("cpu").numpy()
                key = (self.fmt.name, name)
                if key in self.payloads:
                    # reuse the packed bytes from the stats stage: identical
                    # codec, identical input tensor, so the forward pass sees
                    # exactly what was measured.
                    payload = self.payloads[key]
                    n_bytes = len(payload)
                    n_w = int(np.prod(w.shape))
                else:
                    enc = self.fmt.encode(w)
                    payload = enc.payload
                    n_bytes = enc.n_bytes
                    n_w = enc.n_weights
                    self.payloads[key] = payload
                what = self.fmt.decode(payload)
                if what.shape != w.shape:
                    raise AssertionError(f"{name}: shape {what.shape} != {w.shape}")
                tot_b += n_bytes
                tot_n += n_w
                if self.collect:
                    d = what.astype(np.float64) - w.astype(np.float64)
                    self.err2 += float(np.sum(d * d))
                    self.ref2 += float(np.sum(w.astype(np.float64) ** 2))
                    self.per_module.append({
                        "module": name,
                        "n_weights": enc.n_weights,
                        "bytes": enc.n_bytes,
                        "bits_per_weight": enc.bits_per_weight,
                        "nrmse": float(np.sqrt(np.sum(d * d) / max(np.sum(w.astype(np.float64) ** 2), 1e-300))),
                        **{k: v for k, v in enc.meta.items()},
                    })
                mod.weight.data = torch_tensor(what)
            self.bytes_total = tot_b
            self.n_weights = tot_n
            self.bpp_measured = 8.0 * tot_b / tot_n
            if self.bpp_expected is not None:
                if abs(self.bpp_measured - self.bpp_expected) > 1e-6:
                    raise AssertionError(
                        f"bits/weight drift for {self.fmt.name}: "
                        f"{self.bpp_measured} vs stats {self.bpp_expected}"
                    )
            return self
        except BaseException:
            self._restore()
            raise

    def _restore(self):
        for name, mod in self.modules.items():
            mod.weight.data = self.saved[name]

    def __exit__(self, *exc):
        try:
            self._restore()
        finally:
            self.modules.clear()
            self.saved.clear()
        return False


def torch_tensor(arr: np.ndarray):
    import torch

    return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))


# --------------------------------------------------------------------------- #
# Statistics helpers
# --------------------------------------------------------------------------- #
def bootstrap_ratio_ci(var_pw: Sequence[float], base_pw: Sequence[float],
                       n_boot: int = 2000, seed: int = SEED) -> tuple[float, float]:
    """Paired bootstrap over windows.  Windows are resampled with replacement."""
    a = np.asarray(var_pw, dtype=np.float64)
    b = np.asarray(base_pw, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("paired bootstrap needs matching window sets")
    rng = np.random.default_rng(seed)
    n = a.size
    draws = rng.integers(0, n, size=(n_boot, n))
    diffs = (a[draws] - b[draws]).mean(axis=1)
    ratios = np.exp(diffs)
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return float(lo), float(hi)


def sqnr_contract(ref2: float, err2: float):
    """SQNR in dB, honouring the frozen contract's three sentinels verbatim.

    `phase4/CONTRACT.md:83-93` fixes the definition and its edge cases, and says
    never to clamp. The cases are ordered as the contract states them:

        err2 == 0 and ref2 == 0  -> "undefined_0_0"   (0/0, no ratio exists)
        err2 == 0                -> "inf"             (exact reconstruction)
        ref2 == 0                -> "-inf"            (all of the error, none of
                                                       the signal)
        otherwise                -> 10*log10(ref2/err2)

    Returned as a string for the two cases where no finite dB value exists,
    because a float `inf` silently serialises to JSON `Infinity`, which is not
    valid JSON and which downstream readers treat differently from the sentinel
    the contract names.
    """
    if err2 > 0:
        if ref2 > 0:
            return float(10 * math.log10(ref2 / err2))
        return "-inf"
    return "undefined_0_0" if ref2 == 0 else "inf"


def fmt_stats(fmt, model, names: Sequence[str] | None = None,
              store: dict[str, bytes] | None = None) -> dict:
    """Cheap pass: bits/weight, SQNR, NRMSE, clipping -- no forward passes.

    If `store` is given, the packed payload of each tensor is kept in it, keyed by
    (format name, module name), so the PPL stage can reuse the exact same bytes
    instead of re-encoding.
    """
    tot_b = tot_n = 0
    err2 = ref2 = 0.0
    sat_n = 0.0
    at_max = 0.0
    at_min = 0.0
    i8_n = 0.0
    per_module = []
    per_tensor_type: dict[str, list[float]] = {}
    for name, mod in ffn_modules(model):
        if names is not None and name not in names:
            continue
        w = mod.weight.data.float().numpy()
        enc = fmt.encode(w)
        if store is not None:
            store[(fmt.name, name)] = enc.payload
        what = fmt.decode(enc.payload).astype(np.float64)
        wd = w.astype(np.float64)
        d = what - wd
        e2 = float(np.sum(d * d))
        r2 = float(np.sum(wd * wd))
        n = enc.n_weights
        tot_b += enc.n_bytes
        tot_n += n
        err2 += e2
        ref2 += r2
        meta = enc.meta
        if "saturated_frac" in meta:
            sat_n += meta["saturated_frac"] * n
        if "at_qmax_frac" in meta:
            at_max += meta["at_qmax_frac"] * n
        if "at_qmin_frac" in meta:
            at_min += meta["at_qmin_frac"] * n
        if "int8_block_frac" in meta:
            i8_n += meta["int8_block_frac"] * n
        short = name.rsplit(".", 1)[-1]
        per_tensor_type.setdefault(short, []).append(sqnr_contract(r2, e2))
        per_module.append({
            "module": name,
            "shape": list(w.shape),
            "n_weights": n,
            "bytes": enc.n_bytes,
            "bits_per_weight": enc.bits_per_weight,
            "sqnr_db": sqnr_contract(r2, e2),
            "nrmse": float(math.sqrt(e2 / r2)) if r2 > 0 else 0.0,
            **{k: v for k, v in meta.items()},
        })
    nrmse = math.sqrt(err2 / ref2) if ref2 > 0 else 0.0
    return {
        "format": fmt.name,
        "bits_per_weight": 8.0 * tot_b / tot_n,
        "packed_bytes": tot_b,
        "n_weights": tot_n,
        "sqnr_db": sqnr_contract(ref2, err2),
        "nrmse": nrmse,
        "sqnr_by_proj": {k: (float(np.mean([x for x in v if isinstance(x, float)]))
                             if any(isinstance(x, float) for x in v) else "inf")
                         for k, v in per_tensor_type.items()},
        "clipping": {
            "frac_at_qmax": at_max / tot_n if tot_n else 0.0,
            "frac_at_qmin": at_min / tot_n if tot_n else 0.0,
            "frac_saturated": sat_n / tot_n if tot_n else 0.0,
        },
        "per_module": per_module,
        "int8_block_frac": (i8_n / tot_n) if i8_n else None,
    }


def derive_tau(model, verbose: bool = True) -> dict:
    """Fix the mixed-precision threshold from phase-4's curve and the bit budget.

    Two independent constraints, both computed before any Phase-5 perplexity
    exists, so neither can be tuned to the answer:

    1. *Distortion*.  Phase 4 measured PPL ratio for INT4 at group 64 and 32.
       Their weight-domain NRMSEs on this model give
           ratio ~= 1 + c * NRMSE^2
       and solving ratio = 1.05 for NRMSE gives the global distortion budget.
       A per-block budget of half that is used, because block errors add in
       quadrature and only a fraction of blocks may exceed the budget.

    2. *Rate*.  A promoted INT8 block costs 4 extra bits per weight inside that
       block.  With group-32 metadata the all-INT4 base is already 4.52 b/w, so
       the 4.5 b/w budget allows a promoted fraction of exactly
           (4.5 - base_bpp) / 4   -> negative, i.e. zero blocks.
       The rate constraint is therefore reported as binding, and tau from the
       distortion rule is retained only to show which blocks it *would* pick.

    Both are reported; the caller is told plainly when the two disagree.
    """
    g32 = UniformSymmetric("C_uniform_g32", 32, 4)
    g64 = UniformSymmetric("B_uniform_g64", 64, 4)
    s64 = fmt_stats(g64, model)
    s32 = fmt_stats(g32, model)
    n64, n32 = s64["nrmse"], s32["nrmse"]
    c = ((PHASE4_RATIO["int4_g64"] - 1) / n64**2 + (PHASE4_RATIO["int4_g32"] - 1) / n32**2) / 2
    nrmse_target = math.sqrt(0.05 / c)
    tau_distortion = 0.5 * nrmse_target
    base_bpp = s32["bits_per_weight"]
    promoted_allowed = (4.5 - base_bpp) / 4.0  # extra bits of one INT8 block = 4
    frac_allowed = max(0.0, promoted_allowed)

    # Measure what the distortion tau would ACTUALLY promote. The two rules come
    # from different places and are free to disagree; reporting tau without this
    # number is what lets a threshold that promotes 100% of blocks be published
    # next to a rate rule saying 0% are affordable (audit finding D09).
    promoted_by_tau, min_block_nrmse = _promotion_stats(model, tau_distortion)
    contradiction = promoted_by_tau > frac_allowed + 1e-9

    if verbose:
        print(f"  derive_tau: nrmse(g64)={n64:.4f} nrmse(g32)={n32:.4f} c={c:.1f}")
        print(f"    distortion rule -> global NRMSE for 1.05 = {nrmse_target:.4f}, "
              f"tau = {tau_distortion:.4f}")
        print(f"    rate rule       -> base {base_bpp:.4f} b/w, an INT8 block costs +4 b/w, "
              f"budget 4.5 allows promoting {100*frac_allowed:.1f}% of blocks")
        print(f"    tau {tau_distortion:.4f} would promote {100*promoted_by_tau:.2f}% of blocks "
              f"(smallest block NRMSE {min_block_nrmse:.6f})")
        if contradiction:
            print(f"    CONTRADICTION: no affordable tau exists. tau={tau_distortion:.4f} "
                  f"promotes {100*promoted_by_tau:.1f}% but the budget affords "
                  f"{100*frac_allowed:.1f}%. F is reported as degenerate "
                  f"({base_bpp + 4*promoted_by_tau:.4f} b/w), not as a 4.5 b/w format.",
                  flush=True)
    return {"nrmse_g64": n64, "nrmse_g32": n32, "c": c,
            "nrmse_for_1p05": nrmse_target, "tau": tau_distortion,
            "base_bits_per_weight": base_bpp,
            "promotable_block_fraction_at_4p5": frac_allowed,
            "promoted_fraction_by_distortion_tau": promoted_by_tau,
            "min_block_nrmse": min_block_nrmse,
            "rules_contradict": contradiction,
            "rate_constraint_binding": frac_allowed <= 0.0}


def block_errors(w: np.ndarray, block: int = 32) -> np.ndarray:
    """Per-block relative RMS error of uniform INT4 on `w`, no metadata.

    This is the criterion `MixedBlock` promotes on, computed once and shared, so
    the fraction `derive_tau` reports is the fraction the format will act on
    rather than a re-derivation that could drift from it.
    """
    flat = np.asarray(w, dtype=np.float64).reshape(-1, block)
    amax = np.abs(flat).max(axis=1, keepdims=True)
    scale = np.where(amax > 0, amax / 7.0, 1.0)
    q = np.clip(_round_half_even(flat / scale), -7, 7)
    denom = np.sum(flat ** 2, axis=1)
    num = np.sum((q * scale - flat) ** 2, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denom > 0, np.sqrt(num / denom), 0.0)


def promotion_stats(weights: Iterable[np.ndarray], tau: float,
                    block: int = 32) -> tuple[float, float]:
    """Fraction of blocks whose INT4 error exceeds `tau`, and the smallest error.

    The smallest value matters as much as the fraction: if tau sits below it, the
    threshold promotes *every* block, which is how a "mixed" format silently
    becomes plain INT8.
    """
    errs = [block_errors(w, block) for w in weights]
    if not errs:
        return 0.0, math.inf
    err = np.concatenate(errs)
    return float(np.mean(err > tau)), float(err.min())


def _promotion_stats(model, tau: float, block: int = 32) -> tuple[float, float]:
    """`promotion_stats` over the model's FFN weight tensors."""
    return promotion_stats(
        (mod.weight.data.float().numpy() for _, mod in ffn_modules(model)),
        tau, block)


# --------------------------------------------------------------------------- #
# Window sets
# --------------------------------------------------------------------------- #
def window_sets(ids: np.ndarray, n: int = 20, ctx: int = CONTEXT) -> dict[str, list[np.ndarray]]:
    """Two disjoint 20-window sets from different corpus regions.

    `region1` is Phase-4's prefix (windows 0..19) so baselines are comparable.
    `region2` starts at window 300 (token 153,600) -- the far half of WikiText-2
    test.  They are *not* independent samples: both come from the same article
    stream and adjacent windows share a topic and a writing style.  The point of
    the second set is to show whether the effect survives a change of region, not
    to double the effective sample size.
    """
    total = ids.shape[0] // ctx
    out = {}
    out["region1"] = [ids[i * ctx : (i + 1) * ctx] for i in range(n)]
    start = min(300, max(0, total - n))
    out["region2"] = [ids[(start + i) * ctx : (start + i + 1) * ctx] for i in range(n)]
    return out


def set_fingerprint(chunks: Sequence[np.ndarray]) -> str:
    h = hashlib.sha256()
    for c in chunks:
        h.update(np.asarray(c, dtype=np.int64).tobytes())
    return h.hexdigest()[:32]


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--formats", default="all")
    ap.add_argument("--windows", type=int, default=20)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", default=str(RAW / "a_formats.json"))
    ap.add_argument("--jsonl", default=str(RAW / "a_formats.jsonl"))
    ap.add_argument("--stage", choices=["stats", "ppl", "all"], default="all")
    ap.add_argument("--regions", default="region1,region2")
    ap.add_argument("--tau", type=float, default=None,
                    help="mixed-precision threshold; default derived a priori")
    ap.add_argument("--tau-sweep", default="", help="comma list of extra tau values for PPL")
    ap.add_argument("--resume", action="store_true",
                    help="keep rows already present in --out and score only the missing "
                         "(format, region) pairs; the artefact is rewritten in full each "
                         "flush, so a killed run loses at most one evaluation")
    ap.add_argument("--consolidate", default="",
                    help="merge per-format result files (a_per_format/*/formats.json) "
                         "into --out/--jsonl and exit without loading the model. "
                         "Refuses to merge runs scored on different windows, seeds or "
                         "fp32 baselines.")
    ap.add_argument("--dist-stats", default="",
                    help="measure weight and per-block statistics (crest factor, "
                         "kurtosis, tail mass, INT4 block-error distribution and the "
                         "mixed-precision promotion sweep) from the checkpoint and write "
                         "them to this path, then exit.  Reads the safetensors directly, "
                         "so it needs no model and no forward pass.")
    args = ap.parse_args(argv)

    if args.dist_stats:
        write_dist_stats(Path(args.dist_stats))
        return 0

    if args.consolidate:
        pats = [p for p in args.consolidate.split(",") if p]
        sources: list[Path] = []
        for pat in pats:
            sources.extend(sorted(Path().glob(pat)))
        consolidate(sources, Path(args.out), Path(args.jsonl))
        return 0

    import torch

    torch.set_num_threads(4)
    common = _import_common()

    t0 = time.time()
    L = common.load_model()
    ids = L.ids
    model = L.model
    chunks_by_region = window_sets(ids, args.windows)
    regions = [r for r in args.regions.split(",") if r]

    print(f"corpus {ids.shape[0]} tokens; regions: "
          f"{ {k: len(v) for k, v in chunks_by_region.items()} }")

    # ---- window / baseline guard ---------------------------------------- #
    # The cache is keyed by region *and* by the fingerprint of the windows, so a
    # debugging run (--windows 2) cannot overwrite the denominator of the real
    # 20-window ratios.  A fingerprint mismatch is a miss, not an overwrite.
    only_stats = args.stage == "stats"
    fp32_path = RAW / "a_fp32_baseline.json"
    cache: dict[str, dict] = {}
    if fp32_path.exists():
        try:
            cache = json.loads(fp32_path.read_text()).get("entries", {})
        except json.JSONDecodeError:
            cache = {}
    fp32_by_region = {}
    # --stage stats produces no ratio, so it needs no denominator: skip the
    # forward passes rather than spending ~4 min on numbers nobody reads.
    for r in ([] if only_stats else regions):
        fp = set_fingerprint(chunks_by_region[r])
        key = f"{r}:{fp}"
        hit = cache.get(key)
        if hit is not None:
            # identical windows, identical model, identical scoring rule: reusing
            # the fp32 forward pass cannot change the denominator of any ratio.
            fp32_by_region[r] = {
                "perplexity": hit["perplexity"],
                "mean_nll": hit["mean_nll"],
                "n_tokens": hit["n_tokens"],
                "per_window_mean_nll": hit["per_window_mean_nll"],
            }
            print(f"fp32 {r}: PPL={hit['perplexity']:.6f} tok={hit['n_tokens']} "
                  f"({hit['n_windows']}w, cached)")
            continue
        fp32_by_region[r] = common.perplexity(model, chunks_by_region[r])
        print(f"fp32 {r}: PPL={fp32_by_region[r]['perplexity']:.6f} "
              f"tok={fp32_by_region[r]['n_tokens']} ({time.time()-t0:.0f}s)")
        cache[key] = {**{k: fp32_by_region[r][k] for k in
                         ("perplexity", "mean_nll", "n_tokens", "per_window_mean_nll")},
                      "region": r, "window_fingerprint": fp,
                      "n_windows": len(chunks_by_region[r])}
        fp32_path.parent.mkdir(parents=True, exist_ok=True)
        fp32_path.write_text(json.dumps({"provenance": "SIMULATED",
                                         "note": "keyed region:fingerprint; a run "
                                                 "with different windows adds an "
                                                 "entry instead of replacing one",
                                         "entries": cache},
                                        indent=2, default=_jsonable))

    ref = json.loads((PHASE4 / "raw_data" / "a2_baseline.json").read_text())["rows"][0]
    ref_nll = np.asarray(ref["nll_per_window"])
    if only_stats:
        print("stats stage: fp32 denominator not needed, forward passes skipped")
    else:
        got = np.asarray(fp32_by_region["region1"]["per_window_mean_nll"])
        if got.shape != ref_nll.shape:
            # --windows is a debugging knob; the Phase-4 anchor is defined on 20.
            print(f"baseline guard skipped: {got.shape[0]} windows requested, the "
                  f"Phase-4 anchor is defined on {ref_nll.shape[0]}. Any ratio from "
                  "this run is not comparable to Phase 4.")
        else:
            d = np.abs(got - ref_nll)
            if float(d.max()) > 1e-4:
                raise SystemExit(
                    "STOP: fp32 baseline does not reproduce Phase 4 window-for-window "
                    f"(max |dNLL| = {d.max():.3e}). Investigate windows/tokeniser before "
                    "trusting any ratio."
                )
            print(f"baseline reproduces Phase 4 exactly (max |dNLL| = {d.max():.2e}, "
                  f"PPL {fp32_by_region['region1']['perplexity']:.6f} "
                  f"vs {PHASE4_FP32_PPL_20W:.6f})")

    # ---- formats --------------------------------------------------------- #
    which = DEFAULT_FORMATS if args.formats in ("all", "") else [
        s for s in args.formats.split(",") if s
    ]
    tau_info = derive_tau(model)
    tau = args.tau if args.tau is not None else tau_info["tau"]
    fmts = build_formats(which, tau=tau)
    if args.tau_sweep:
        for t in [float(x) for x in args.tau_sweep.split(",") if x]:
            fmts.append(MixedBlock(f"F_mixed_block_tau{t:g}", 32, t))

    rows: list[dict] = []
    jsonl: list[dict] = []
    stats_by_fmt: dict[str, dict] = {}
    payloads: dict[tuple[str, str], bytes] = {}

    def _free_payloads() -> None:
        payloads.clear()

    # Fresh stats are needed both for the report table and for the bits/weight
    # guard in QuantizedFFN; --stage ppl reuses whatever a previous run wrote.
    prior_stats: dict[str, dict] = {}
    if args.stage == "ppl" and Path(args.out).exists():
        try:
            prior_stats = json.loads(Path(args.out).read_text()).get("stats", {})
        except json.JSONDecodeError:
            prior_stats = {}

    # --resume: a shared 13 GiB machine OOM-kills long runs, so the experiment
    # is scored in batches.  Carrying the finished rows forward means the final
    # artefact is one table, not a merge step performed by hand.
    done: set[tuple[str, str]] = set()
    if args.resume and Path(args.out).exists():
        try:
            prev = json.loads(Path(args.out).read_text())
        except json.JSONDecodeError:
            prev = {}
        rows = list(prev.get("rows", []))
        prior_stats = {**prev.get("stats", {}), **prior_stats}
        done = {(r["format"], r["region"]) for r in rows}
        if Path(args.jsonl).exists():
            for line in Path(args.jsonl).read_text().splitlines():
                if line.strip():
                    jsonl.append(json.loads(line))
        print(f"resume: {len(rows)} row(s) already scored, "
              f"{len(done)} (format, region) pair(s) done")
        # stats for formats scored in earlier processes must survive this flush,
        # otherwise a batched run would publish a table with holes in it.
        stats_by_fmt.update(prior_stats)

    if only_stats:
        print("\n--- stage: stats (packed size, SQNR, clipping) ---")
        for fmt in fmts:
            stats_by_fmt[fmt.name] = fmt_stats(fmt, model)
        for name, s in stats_by_fmt.items():
            _print_stats_line(name, s)

    # ---- PPL: format-outer, region-inner --------------------------------- #
    # One encode per format, reused for both regions: the packed bytes are the
    # only artefact that matters, so the forward pass for region2 uses exactly
    # the payload region1 was scored with.
    if not only_stats:
        print("\n--- stage: ppl (physical overwrite, unmodified forward) ---")
        for r in regions:
            if ("fp32", r) in done:
                continue
            base = fp32_by_region[r]
            rows.append({
                "format": "fp32", "region": r, "windows": len(chunks_by_region[r]),
                "ppl": base["perplexity"], "ppl_ratio": 1.0,
                "ci95": [1.0, 1.0], "nll": base["mean_nll"],
                "n_tokens": base["n_tokens"], "bits_per_weight": 32.0,
                "sqnr_db": "inf", "nrmse": 0.0,
                "clipping": {"frac_at_qmax": 0.0, "frac_at_qmin": 0.0,
                             "frac_saturated": 0.0},
                "packed_bytes": 4 * 3 * 24 * 4864 * 896,
                "provenance": "SIMULATED",
                "window_fingerprint": set_fingerprint(chunks_by_region[r]),
            })
        for fmt in fmts:
            st = stats_by_fmt.get(fmt.name) or prior_stats.get(fmt.name)
            packed = bool(payloads)
            if st is None or not packed:
                # one encode: yields both the stats table and the bytes the
                # forward pass will consume.
                st = fmt_stats(fmt, model, store=payloads)
                stats_by_fmt[fmt.name] = st
            if args.stage == "all":
                _print_stats_line(fmt.name, st)
            bpp = st["bits_per_weight"]
            for r in regions:
                if (fmt.name, r) in done:
                    continue
                base = fp32_by_region[r]
                t1 = time.time()
                with QuantizedFFN(model, fmt, bpp_expected=bpp, payloads=payloads) as q:
                    ppl = common.perplexity(model, chunks_by_region[r])
                lo, hi = bootstrap_ratio_ci(ppl["per_window_mean_nll"],
                                            base["per_window_mean_nll"],
                                            seed=args.seed)
                rows.append({
                    "format": fmt.name, "region": r,
                    "windows": len(chunks_by_region[r]),
                    "ppl": ppl["perplexity"],
                    "ppl_ratio": ppl["perplexity"] / base["perplexity"],
                    "ci95": [lo, hi],
                    "nll": ppl["mean_nll"],
                    "n_tokens": ppl["n_tokens"],
                    "bits_per_weight": q.bpp_measured,
                    "sqnr_db": st.get("sqnr_db", None),
                    "nrmse": st.get("nrmse", None),
                    "sqnr_by_proj": st.get("sqnr_by_proj", None),
                    "clipping": st.get("clipping", None),
                    "packed_bytes": q.bytes_total,
                    "provenance": "SIMULATED",
                    "window_fingerprint": set_fingerprint(chunks_by_region[r]),
                })
                for i, v in enumerate(ppl["per_window_mean_nll"]):
                    jsonl.append({
                        "format": fmt.name, "region": r, "window": i,
                        "mean_nll": v, "baseline_mean_nll": base["per_window_mean_nll"][i],
                        "n_tokens": common.CONTEXT - 1,
                        "bits_per_weight": q.bpp_measured,
                        "provenance": "SIMULATED",
                    })
                print(f"  {fmt.name:28s} {r} PPL={ppl['perplexity']:.4f} "
                      f"ratio={ppl['perplexity']/base['perplexity']:.4f} "
                      f"[{lo:.4f},{hi:.4f}] {q.bpp_measured:.4f} b/w "
                      f"({time.time()-t1:.0f}s)", flush=True)
                _flush(args, rows, jsonl, fp32_by_region, stats_by_fmt, tau_info, args.seed)
            _free_payloads()

    _flush(args, rows, jsonl, fp32_by_region, stats_by_fmt, tau_info, args.seed)
    print(f"\nwrote {args.out} and {args.jsonl} ({time.time()-t0:.0f}s)")
    return 0


def write_dist_stats(path: Path) -> dict:
    """Measure the weight distribution and the promotion sweep from the checkpoint.

    Every claim the report makes about *why* 4 bits fails has to come from a
    measurement, so this reads the safetensors directly rather than going through
    a loaded model: no forward pass, no 2 GB of torch weights, and it cannot be
    confused with a PPL run.

    Note the framework: `safe_open(..., framework="np")` raises
    `TypeError: data type 'bfloat16' not understood` for this checkpoint, so the
    tensors come back as torch bf16 and are upcast here.  bf16 -> fp32 is exact
    (every bf16 value is representable in fp32), so the statistics below are the
    statistics of the stored weights, not of a rounded copy.
    """
    from safetensors import safe_open

    from common import MODEL_DIR

    ckpt = Path(MODEL_DIR) / "model.safetensors"
    per_proj: dict[str, dict] = {}
    errs: list[np.ndarray] = []

    with safe_open(str(ckpt), framework="pt") as f:
        keys = sorted(k for k in f.keys()
                      if ".mlp." in k and k.endswith(".weight"))
        for k in keys:
            short = k.split(".")[-2]
            if short not in FFN_SHORT:
                continue
            w = f.get_tensor(k).float().numpy().astype(np.float64)
            d = per_proj.setdefault(short, {"n": 0, "beyond5": 0,
                                            "crest": [], "kurtosis": [], "sigma": []})
            row_rms = np.sqrt((w ** 2).mean(axis=1, keepdims=True))
            d["crest"].append(float(np.median(
                np.abs(w).max(axis=1) / np.maximum(row_rms[:, 0], 1e-30))))
            mu, var = float(w.mean()), float(w.var())
            d["kurtosis"].append(float(((w - mu) ** 4).mean() / var ** 2))
            d["sigma"].append(float(np.sqrt(var)))
            d["beyond5"] += int((np.abs(w - mu) > 5 * np.sqrt(var)).sum())
            d["n"] += w.size
            errs.append(block_errors(w))

    err = np.concatenate(errs)
    sweep = []
    for tau in (0.03, 0.05, 0.065, 0.08, 0.10, 0.12, 0.15):
        frac = float((err > tau).mean())
        sweep.append({"tau": tau, "promoted_fraction": frac,
                      "bits_if_int8_escape": 4.5 + 4.0 * frac,
                      "bits_if_int6_escape": 4.5 + 2.0 * frac})

    payload = {
        "provenance": "SIMULATED",
        "checkpoint": str(ckpt),
        "note": ("measured from the stored bf16 weights, upcast exactly to fp32; "
                 "no model instantiated, no forward pass"),
        "n_weights": int(sum(d["n"] for d in per_proj.values())),
        "n_blocks": int(err.size),
        "block_nrmse": {
            "min": float(err.min()),
            "p5": float(np.percentile(err, 5)),
            "p25": float(np.percentile(err, 25)),
            "p50": float(np.percentile(err, 50)),
            "p75": float(np.percentile(err, 75)),
            "p95": float(np.percentile(err, 95)),
            "max": float(err.max()),
        },
        "per_projection": {
            p: {
                "n_weights": d["n"],
                "crest_factor_median": float(np.mean(d["crest"])),
                "sigma": float(np.mean(d["sigma"])),
                "kurtosis": float(np.mean(d["kurtosis"])),
                "beyond_5sigma": d["beyond5"],
                "beyond_5sigma_frac": d["beyond5"] / d["n"],
            }
            for p, d in per_proj.items()
        },
        "promotion_sweep": sweep,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {path}: {payload['n_blocks']:,} blocks, "
          f"block NRMSE p50 {payload['block_nrmse']['p50']:.4f}, "
          f"min {payload['block_nrmse']['min']:.6f}")
    return payload


def consolidate(sources: Sequence[Path], out: Path, jsonl_out: Path) -> dict:
    """Merge per-format result files into one artefact.

    The sweep runs one format per process because peak RSS for two formats
    exceeds free memory on this box, so the deliverable is assembled here.  Two
    things are *checked* rather than assumed, because either would silently
    destroy comparability:

    * every source must have been scored on the same windows (same fingerprint)
      and the same seed, and
    * the fp32 baseline must agree window-for-window across sources.  A ratio is
      only meaningful against the denominator it was divided by, so a mismatch
      is an error, not a warning.
    """
    rows: list[dict] = []
    seen: set[tuple[str, str]] = set()
    stats: dict[str, dict] = {}
    baseline: dict[str, dict] = {}
    config: dict | None = None
    recs: list[dict] = []
    rec_seen: set[tuple[str, str, int]] = set()
    used: list[str] = []

    for path in sources:
        if not path.exists():
            continue
        d = json.loads(path.read_text())
        cfg = d.get("config", {})
        if config is None:
            config = cfg
        else:
            for k in ("windows_per_region", "seed", "context", "scoring"):
                if cfg.get(k) != config.get(k):
                    raise SystemExit(
                        f"cannot merge {path}: config[{k!r}] is {cfg.get(k)!r} but "
                        f"earlier sources say {config.get(k)!r}. Ratios from "
                        "different window sets or seeds are not comparable.")
        for r, b in d.get("baseline", {}).items():
            if r in baseline:
                a_, b_ = np.asarray(baseline[r]["per_window_mean_nll"]), \
                    np.asarray(b["per_window_mean_nll"])
                if a_.shape != b_.shape or not np.allclose(a_, b_, atol=1e-9):
                    raise SystemExit(
                        f"cannot merge {path}: the fp32 baseline for {r} differs "
                        "from the baseline used by earlier sources. Every ratio "
                        "must share one denominator.")
            else:
                baseline[r] = b
        s = d.get("stats", {})
        for k, v in s.items():
            if k in stats and abs(stats[k]["bits_per_weight"]
                                  - v["bits_per_weight"]) > 1e-9:
                raise SystemExit(f"cannot merge {path}: two different "
                                 f"bits/weight for format {k}")
            stats[k] = v
        for row in d.get("rows", []):
            key = (row["format"], row["region"])
            if key in seen:
                continue
            seen.add(key)
            rows.append(row)
        jl = path.with_name("windows.jsonl")
        if jl.exists():
            for line in jl.read_text().splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                rk = (rec["format"], rec["region"], int(rec["window"]))
                if rk in rec_seen:
                    continue
                rec_seen.add(rk)
                recs.append(rec)
        used.append(str(path))

    order = {n: i for i, n in enumerate(DEFAULT_FORMATS)}
    rows.sort(key=lambda r: (r["region"], order.get(r["format"], 99), r["format"]))
    recs.sort(key=lambda r: (r["region"], order.get(r["format"], 99),
                             r["format"], int(r["window"])))

    payload = {
        "experiment": "phase5_agent_a_quantization_formats",
        "provenance": "SIMULATED",
        "note": (
            "Weight-only quantisation of the FFN (gate/up/down) of Qwen2.5-0.5B. "
            "Every row is a real codec: encode() produces packed bytes at the "
            "stated width and decode() of those bytes is what the forward pass "
            "sees. bits_per_weight is 8*packed_bytes/n_weights, not an estimate. "
            "Method: physical weight overwrite + unmodified torch forward "
            "(Gate-1). Assembled by consolidate() from one file per format; "
            "same windows, same seed, one shared fp32 denominator, enforced."
        ),
        "sources": used,
        "config": config or {},
        "thresholds": {"target": 1.05, "bits_budget": 4.5},
        "formats": {name: spec_for(name)
                    for name in {r["format"] for r in rows} - {"fp32"}},
        "stats": stats,
        "rows": rows,
        "baseline": baseline,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, default=_jsonable))
    jsonl_out.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_out.open("w") as fh:
        for rec in recs:
            fh.write(json.dumps(rec, default=_jsonable) + "\n")
    print(f"consolidated {len(used)} source(s): {len(rows)} row(s), "
          f"{len(stats)} format(s), {len(recs)} per-window record(s)")
    return payload


def _print_stats_line(name: str, s: dict) -> None:
    sq = s["sqnr_db"]
    extra = ""
    if s.get("int8_block_frac") is not None:
        extra = f"  INT8 blocks {100*s['int8_block_frac']:.2f}%"
    print(f"  {name:28s} {s['bits_per_weight']:.4f} b/w  "
          f"SQNR {sq if isinstance(sq, str) else f'{sq:.2f} dB'}  "
          f"NRMSE {s['nrmse']:.4f}  clip {s['clipping']['frac_saturated']*100:.3f}%{extra}",
          flush=True)


def _flush(args, rows, jsonl, fp32_by_region, stats_by_fmt, tau_info, seed) -> None:
    payload = {
        "experiment": "phase5_agent_a_quantization_formats",
        "provenance": "SIMULATED",
        "note": (
            "Weight-only quantisation of the FFN (gate/up/down) of Qwen2.5-0.5B. "
            "Every row is a real codec: encode() produces packed bytes at the stated "
            "width and decode() of those bytes is what the forward pass sees. "
            "bits_per_weight is 8*packed_bytes/n_weights, not an estimate. "
            "Method: physical weight overwrite + unmodified torch forward (Gate-1)."
        ),
        "config": {
            "model": "Qwen2.5-0.5B",
            "checkpoint": str(PHASE4 / "models" / "Qwen2.5-0.5B"),
            "checkpoint_dtype": "bfloat16 on disk, loaded as float32 (exact upcast)",
            "corpus": str(PHASE4 / "data" / "wikitext2_test.txt"),
            "context": CONTEXT,
            "windows_per_region": args.windows,
            "regions": {
                "region1": "windows 0..19 = Phase-4 prefix",
                "region2": "windows 300..319 (token offset 153600)",
                "independence": "NOT independent; adjacent windows share topic and style",
            },
            "seed": seed,
            "scoring": "all positions except index 0 of each window",
            "rounding": "round-half-to-even (np.rint) except where stated",
            "bootstrap": {"n_boot": 2000, "paired": True, "resample": "windows"},
            "tau_derivation": tau_info,
        },
        "thresholds": {"target": 1.05, "bits_budget": 4.5},
        "formats": {
            # 'fp32' is the reference row, not a quantisation format, so it has
            # no published spec.  Including it here raised
            # KeyError: "no published spec for format 'fp32'" after the first
            # region of every run had already been measured and lost.
            name: spec_for(name)
            for name in {r["format"] for r in rows} - {"fp32"}
        },
        "stats": {k: {kk: vv for kk, vv in v.items() if kk != "per_module"}
                  for k, v in stats_by_fmt.items()},
        "rows": rows,
        "baseline": {k: {"ppl": v["perplexity"], "nll": v["mean_nll"],
                         "n_tokens": v["n_tokens"],
                         "per_window_mean_nll": v["per_window_mean_nll"]}
                     for k, v in fp32_by_region.items()},
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, default=_jsonable))
    jl = Path(args.jsonl)
    jl.parent.mkdir(parents=True, exist_ok=True)
    with jl.open("w") as fh:
        for rec in jsonl:
            fh.write(json.dumps(rec, default=_jsonable) + "\n")


def _jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float):
        if math.isinf(o):
            return "inf" if o > 0 else "-inf"
        if math.isnan(o):
            return "nan"
        return o
    raise TypeError(f"not JSON serialisable: {type(o)}")


if __name__ == "__main__":
    raise SystemExit(main())
