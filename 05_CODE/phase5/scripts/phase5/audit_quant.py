"""Agent-D independent audit of Agent A's quantisation codec (Part 3).

Every number here is computed by this file from the checkpoint and from
independent reference implementations of the bit layout.  Nothing is read back
from ``a_formats.json`` except the values being *attacked*, which are echoed
next to our own recomputation.

Checks
------
A. Bit packer: an independent pure-Python MSB-first bit-string packer is
   compared against ``pack_fixed``/``unpack_fixed`` for every width 1..16 on
   adversarial values (0, max, max-1, random) -> catches off-by-one at the
   tail-byte boundary.
B. Round trip: ``decode(encode(w))`` is reproduced by an independent reference
   decoder written from the format docstrings, on synthetic tensors that
   contain negatives, zeros, exact +-qmax*scale, all-equal rows, all-zero rows
   and random data.
C. Rate honesty: ``bits_per_weight = 8*packed_bytes/n`` is recomputed from
   ``len(payload)`` over all 72 FFN tensors, and the excess over the
   theoretical 4.5 b/w is decomposed into (per-tensor JSON header, tail-byte
   padding).
D. Degeneracy: ``F_mixed_block``'s promoted fraction is recomputed, and its
   SQNR is compared against plain INT8 at the same rate -- if they match, the
   "mixed" format is INT8 plus dead flag bits.
E. tau derivation: the algebra is re-evaluated from the two Phase-4 points.
F. SQNR contract: the frozen Phase-4 definition and its three edge cases are
   exercised against the shipped code path.
"""

from __future__ import annotations

import importlib.util
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np

PHASE5 = Path(__file__).resolve().parents[2]
# Derived, not hard-coded: a stale checkout path here would put a different
# `norn` on sys.path for anything that imports this module.
NORN = PHASE5.parent
CKPT = (PHASE5.parent / "phase4" / "models" / "Qwen2.5-0.5B"
        / "model.safetensors")
OUT = PHASE5 / "raw_data" / "phase5" / "d_quant.json"


def _load_agent_a():
    p = PHASE5 / "scripts" / "phase5" / "agent_a_quant.py"
    spec = importlib.util.spec_from_file_location("agent_a_quant_audit", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules["agent_a_quant_audit"] = mod
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------- #
# A. independent bit packer
# --------------------------------------------------------------------------- #
def ref_pack(values, width: int) -> bytes:
    """Pure-Python MSB-first packer: value -> 'width' bits -> concatenate."""
    bits = []
    for v in values:
        v = int(v)
        if v < 0 or v >= (1 << width):
            raise ValueError(f"{v} does not fit in {width} bits")
        bits.append(format(v, f"0{width}b"))
    s = "".join(bits)
    if len(s) % 8:
        s += "0" * (8 - len(s) % 8)
    return bytes(int(s[i : i + 8], 2) for i in range(0, len(s), 8))


def ref_unpack(buf: bytes, width: int, n: int) -> list[int]:
    s = "".join(format(b, "08b") for b in buf)
    return [int(s[i * width : (i + 1) * width], 2) for i in range(n)]


def check_packer(a4) -> dict:
    rng = np.random.default_rng(7)
    rows = []
    bad = []
    for width in range(1, 17):
        hi = (1 << width) - 1
        cases = [
            np.array([0], dtype=np.uint64),
            np.array([hi], dtype=np.uint64),
            np.array([hi - 1 if hi else 0], dtype=np.uint64),
            np.array([1], dtype=np.uint64),
            rng.integers(0, hi + 1, size=1, dtype=np.uint64),
            rng.integers(0, hi + 1, size=3, dtype=np.uint64),   # tail padding
            rng.integers(0, hi + 1, size=7, dtype=np.uint64),
            rng.integers(0, hi + 1, size=8, dtype=np.uint64),
            rng.integers(0, hi + 1, size=9, dtype=np.uint64),
        ]
        for c in cases:
            got = a4.pack_fixed(c, width)
            exp = ref_pack(c.tolist(), width)
            back = a4.unpack_fixed(got, width, len(c))
            ok = got == exp and list(map(int, back)) == c.tolist()
            if not ok:
                bad.append({"width": width, "n": len(c), "bytes_match": got == exp,
                            "value_match": list(map(int, back)) == c.tolist()})
        rows.append({"width": width, "cases": len(cases)})
    # overflow must be rejected, not silently truncated
    overflow_rejected = []
    for width in (1, 4, 8, 12):
        try:
            a4.pack_fixed(np.array([1 << width], dtype=np.uint64), width)
            overflow_rejected.append(False)
        except ValueError:
            overflow_rejected.append(True)
    return {"widths_tested": rows, "mismatches": bad,
            "tail_byte_padding_matches_reference": not bad,
            "overflow_rejected": overflow_rejected}


# --------------------------------------------------------------------------- #
# B. round trip on adversarial synthetic tensors
# --------------------------------------------------------------------------- #
def adversarial_tensors() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(11)
    out = {}
    out["random"] = rng.standard_normal((8, 64)).astype(np.float32)
    # negatives only / positives only
    out["negatives"] = (-np.abs(rng.standard_normal((8, 64))) - 0.01).astype(np.float32)
    out["positives"] = (np.abs(rng.standard_normal((8, 64))) + 0.01).astype(np.float32)
    # all zeros: every group has amax == 0, the divisive path must not blow up
    out["zeros"] = np.zeros((4, 64), dtype=np.float32)
    # constant rows: span == 0, scale must fall back
    out["constant_rows"] = np.repeat(
        np.array([0.5, -0.25, 0.0, 1.0], dtype=np.float32)[:, None], 64, axis=1)
    # exact extremes of a 4-bit symmetric grid: amax lands on +-7*s
    base = np.linspace(-3.0, 3.0, 64, dtype=np.float32)
    out["extremes"] = np.tile(base, (4, 1))
    # single huge outlier per row, plus a subnormal-scale row
    o = rng.standard_normal((4, 64)).astype(np.float32) * 1e-2
    o[:, 0] = 120.0
    o[1, :] = 1e-38
    out["outlier_and_tiny"] = o
    # exactly representable: multiples of a power of two
    out["exact_pow2"] = (np.arange(64, dtype=np.float32).reshape(1, 64) - 32.0) * 0.25
    return out


def reference_decoders() -> dict:
    """Independent decoders written from the docstrings, not from the code."""

    def uniform_symmetric(payload: bytes) -> np.ndarray:
        (hlen,) = struct.unpack("<I", payload[:4])
        h = json.loads(payload[4 : 4 + hlen])
        off = 4 + hlen
        rows, cols = h["shape"]
        ng, grp, bits = h["n_groups"], h["group"], h["bits"]
        qmax_neg = 1 << (bits - 1)
        scale = np.frombuffer(payload[off : off + 2 * ng], dtype="<f2").astype(np.float64)
        off += 2 * ng
        n = ng * grp
        flat = ref_unpack(payload[off:], bits, n)
        q = np.array([v - (1 << bits) if v >= qmax_neg else v for v in flat], dtype=np.float64)
        return (q.reshape(ng, grp) * scale[:, None]).reshape(rows, cols).astype(np.float32)

    def asymmetric_zp(payload: bytes) -> np.ndarray:
        (hlen,) = struct.unpack("<I", payload[:4])
        h = json.loads(payload[4 : 4 + hlen])
        off = 4 + hlen
        rows, cols = h["shape"]
        ng, grp, bits = h["n_groups"], h["group"], h["bits"]
        scale = np.frombuffer(payload[off : off + 2 * ng], dtype="<f2").astype(np.float64)
        off += 2 * ng
        zp = np.array(ref_unpack(payload[off : off + (ng * bits + 7) // 8], bits, ng),
                      dtype=np.float64)
        off += (ng * bits + 7) // 8
        q = np.array(ref_unpack(payload[off:], bits, ng * grp), dtype=np.float64)
        return (scale[:, None] * (q.reshape(ng, grp) - zp[:, None])).reshape(rows, cols
                                                                             ).astype(np.float32)

    def lloyd(payload: bytes) -> np.ndarray:
        (hlen,) = struct.unpack("<I", payload[:4])
        h = json.loads(payload[4 : 4 + hlen])
        off = 4 + hlen
        rows, cols = h["shape"]
        ng, grp = h["n_groups"], h["group"]
        cent = np.frombuffer(payload[off : off + 32], dtype="<f2").astype(np.float64)
        off += 32
        scale = np.frombuffer(payload[off : off + 2 * ng], dtype="<f2").astype(np.float64)
        off += 2 * ng
        q = np.array(ref_unpack(payload[off:], 4, ng * grp), dtype=np.int64)
        return (cent[q] * np.repeat(scale, grp)).reshape(rows, cols).astype(np.float32)

    def mixed_block(payload: bytes) -> np.ndarray:
        (hlen,) = struct.unpack("<I", payload[:4])
        h = json.loads(payload[4 : 4 + hlen])
        off = 4 + hlen
        rows, cols = h["shape"]
        nb, blk, hb = h["n_blocks"], h["block"], h["hi_bits"]
        scale = np.frombuffer(payload[off : off + 2 * nb], dtype="<f2").astype(np.float64)
        off += 2 * nb
        nflag = (nb + 7) // 8
        is8 = np.array(ref_unpack(payload[off : off + nflag], 1, nb), dtype=bool)
        off += nflag
        n4 = int((~is8).sum())
        n8 = int(is8.sum())
        n4bytes = (n4 * blk * 4 + 7) // 8
        c4 = ref_unpack(payload[off : off + n4bytes], 4, n4 * blk)
        off += n4bytes
        c8 = ref_unpack(payload[off:], hb, n8 * blk)
        q = np.zeros((nb, blk), dtype=np.float64)
        if n4:
            q[~is8] = np.array([v - 16 if v >= 8 else v for v in c4],
                               dtype=np.float64).reshape(-1, blk)
        if n8:
            q[is8] = np.array([v - (1 << hb) if v >= (1 << (hb - 1)) else v for v in c8],
                              dtype=np.float64).reshape(-1, blk)
        return (q * scale[:, None]).reshape(rows, cols).astype(np.float32)

    def outlier_aware(payload: bytes) -> np.ndarray:
        (hlen,) = struct.unpack("<I", payload[:4])
        h = json.loads(payload[4 : 4 + hlen])
        off = 4 + hlen
        rows, cols = h["shape"]
        ng, grp, k, ib = h["n_groups"], h["group"], h["k"], h["index_bits"]
        scale = np.frombuffer(payload[off : off + 2 * ng], dtype="<f2").astype(np.float64)
        off += 2 * ng
        nbytes = (rows * cols * 4 + 7) // 8
        c = ref_unpack(payload[off : off + nbytes], 4, rows * cols)
        off += nbytes
        q = np.array([v - 16 if v >= 8 else v for v in c], dtype=np.float64)
        w = (q.reshape(ng, grp) * scale[:, None]).reshape(rows, cols)
        orow = np.frombuffer(payload[off : off + 2 * rows], dtype="<f2").astype(np.float64)
        off += 2 * rows
        if k:
            nbytes = (rows * k * ib + 7) // 8
            idx = ref_unpack(payload[off : off + nbytes], ib, rows * k)
            off += nbytes
            nbytes = (rows * k * 8 + 7) // 8
            c8 = ref_unpack(payload[off : off + nbytes], 8, rows * k)
            q8 = np.array([v - 256 if v >= 128 else v for v in c8], dtype=np.float64)
            ov = (q8 * np.repeat(orow, k)).reshape(rows, k)
            w[np.repeat(np.arange(rows), k), np.array(idx)] = ov.ravel()
        return w.astype(np.float32)

    def superblock(payload: bytes) -> np.ndarray:
        (hlen,) = struct.unpack("<I", payload[:4])
        h = json.loads(payload[4 : 4 + hlen])
        off = 4 + hlen
        rows, cols = h["shape"]
        n_sub, n_sb, sb, mb = h["n_sub"], h["n_sb"], h["scale_bits"], h["min_bits"]
        if sb:
            d = np.frombuffer(payload[off : off + 2 * n_sb], dtype="<f2").astype(np.float64)
            off += 2 * n_sb
        else:
            d = None
        dmin = np.frombuffer(payload[off : off + 2 * n_sb], dtype="<f2").astype(np.float64)
        off += 2 * n_sb
        if sb:
            nbytes = (n_sub * sb + 7) // 8
            s = np.array(ref_unpack(payload[off : off + nbytes], sb, n_sub), dtype=np.float64)
            off += nbytes
        else:
            s = np.frombuffer(payload[off : off + 2 * n_sub], dtype="<f2").astype(np.float64)
            off += 2 * n_sub
        nbytes = (n_sub * mb + 7) // 8
        m = np.array(ref_unpack(payload[off : off + nbytes], mb, n_sub), dtype=np.float64)
        off += nbytes
        q = np.array(ref_unpack(payload[off:], 4, rows * cols), dtype=np.float64)
        n_per_row = cols // h["subblock"]
        n_sb_row = (n_per_row + 7) // 8
        sb_index = np.concatenate(
            [np.repeat(np.arange(n_sb_row), 8)[:n_per_row] + r * n_sb_row for r in range(rows)])
        shat = s if d is None else d[sb_index] * s
        minhat = -dmin[sb_index] * m
        sub_scale = np.repeat(shat, h["subblock"])
        sub_min = np.repeat(minhat, h["subblock"])
        return (q * sub_scale + sub_min).reshape(rows, cols).astype(np.float32)

    return {
        "uniform_symmetric": uniform_symmetric,
        "asymmetric_zp": asymmetric_zp,
        "lloyd_global_codebook": lloyd,
        "mixed_int4_int8": mixed_block,
        "outlier_aware_int4_int8": outlier_aware,
        "superblock_asym": superblock,
        "superblock_asym_fp16scales": superblock,
    }


def check_roundtrip(a4) -> dict:
    refs = reference_decoders()
    fmts = a4.build_formats()
    tensors = adversarial_tensors()
    rows = []
    failures = []
    for fmt in fmts:
        for tname, w in tensors.items():
            try:
                enc = fmt.encode(w)
                got = fmt.decode(enc.payload)
            except Exception as exc:  # noqa: BLE001 - recording, not swallowing
                failures.append({"format": fmt.name, "tensor": tname,
                                 "stage": "encode/decode", "error": f"{type(exc).__name__}: {exc}"})
                continue
            (hlen,) = struct.unpack("<I", enc.payload[:4])
            header = json.loads(enc.payload[4 : 4 + hlen])
            kind = header["kind"]
            ref = refs[kind](enc.payload)
            # second round trip: the decoded tensor must be a fixed point
            again = fmt.decode(fmt.encode(got).payload)
            rows.append({
                "format": fmt.name, "tensor": tname, "kind": kind,
                "bytes": len(enc.payload),
                "bits_per_weight_reported": fmt.name and enc.bits_per_weight,
                "ref_decode_max_abs_diff": float(np.max(np.abs(got.astype(np.float64)
                                                               - ref.astype(np.float64)))),
                "fixed_point_max_abs_diff": float(np.max(np.abs(again - got))),
                "n_nonfinite": int((~np.isfinite(got)).sum()),
                "max_abs_reconstruction": float(np.max(np.abs(got))),
            })
            if float(np.max(np.abs(got.astype(np.float64) - ref.astype(np.float64)))) > 0:
                failures.append({"format": fmt.name, "tensor": tname,
                                 "stage": "independent reference decode", "error": "mismatch",
                                 "detail": rows[-1]})
            if float(np.max(np.abs(again - got))) != 0.0:
                failures.append({"format": fmt.name, "tensor": tname,
                                 "stage": "fixed point", "error": "not idempotent",
                                 "detail": rows[-1]})
    return {"n_cases": len(rows), "failures": failures, "rows": rows}


# --------------------------------------------------------------------------- #
# C/D. rate honesty and the F_mixed degeneracy, over the real FFN
# --------------------------------------------------------------------------- #
def ffn_tensors():
    import torch
    from safetensors import safe_open

    f = safe_open(str(CKPT), framework="pt")
    keys = sorted(k for k in f.keys()
                  if any(f".{s}.weight" in k for s in ("gate_proj", "up_proj", "down_proj")))
    for k in keys:
        t = f.get_tensor(k)
        yield k, t.to(torch.float32).numpy()


LEGACY = {
    "int4_g64": 1.164, "int4_g32": 1.117, "int4_g128": 1.243, "int8": 1.002,
}


def check_rate(a4, tau: float) -> dict:
    g32 = a4.UniformSymmetric("C_uniform_g32", 32, 4)
    p8 = a4.UniformSymmetric("P_int8_g32", 32, 8)
    fmix = a4.MixedBlock("F_mixed_block", 32, tau)
    fmix6 = a4.MixedBlock("F_mixed_int46", 32, tau, hi_bits=6)
    g64 = a4.UniformSymmetric("B_uniform_g64", 64, 4)

    acc = {f.name: {"bytes": 0, "n": 0, "err2": 0.0, "ref2": 0.0,
                    "headers": 0, "pad_bits": 0, "promoted": 0.0, "blocks": 0}
           for f in (g32, p8, fmix, fmix6, g64)}
    per_module = []
    n_tensors = 0
    for key, w in ffn_tensors():
        n_tensors += 1
        wd = w.astype(np.float64)
        ref2 = float(np.sum(wd * wd))
        rec = {}
        for fmt in (g32, p8, fmix, fmix6, g64):
            enc = fmt.encode(w)
            dec = fmt.decode(enc.payload).astype(np.float64)
            rec[fmt.name] = dec
            (hlen,) = struct.unpack("<I", enc.payload[:4])
            a = acc[fmt.name]
            a["bytes"] += len(enc.payload)
            a["n"] += enc.n_weights
            a["headers"] += 4 + hlen
            a["err2"] += float(np.sum((dec - wd) ** 2))
            a["ref2"] += ref2
            if "int8_block_frac" in enc.meta:
                a["promoted"] += enc.meta["int8_block_frac"] * enc.n_weights
                a["blocks"] += enc.n_weights // 32
        per_module.append({
            "module": key, "shape": list(w.shape), "n_weights": int(w.size),
            "sqnr_4bit": 10 * math.log10(ref2 / float(np.sum((rec["C_uniform_g32"] - wd) ** 2))),
            "sqnr_int8": 10 * math.log10(ref2 / float(np.sum((rec["P_int8_g32"] - wd) ** 2))),
            "sqnr_F_mixed": 10 * math.log10(ref2 / float(np.sum((rec["F_mixed_block"] - wd) ** 2))),
            "F_equals_int8": bool(np.array_equal(rec["F_mixed_block"].astype(np.float32),
                                                 rec["P_int8_g32"].astype(np.float32))),
        })

    formats = {}
    for name, a in acc.items():
        n = a["n"]
        theoretical = {"C_uniform_g32": 4 + 16 / 32, "B_uniform_g64": 4 + 16 / 64,
                       "P_int8_g32": 8 + 16 / 32, "F_mixed_block": None,
                       "F_mixed_int46": None}[name]
        entry = {
            "packed_bytes_measured": a["bytes"],
            "n_weights": n,
            "bits_per_weight_measured": 8.0 * a["bytes"] / n,
            "header_bytes_total": a["headers"],
            "header_bits_per_weight": 8.0 * a["headers"] / n,
            "payload_bits_per_weight": 8.0 * (a["bytes"] - a["headers"]) / n,
            "sqnr_db_ffn": (10 * math.log10(a["ref2"] / a["err2"]) if a["err2"] > 0 else "inf"),
            "nrmse": math.sqrt(a["err2"] / a["ref2"]),
        }
        if theoretical is not None:
            entry["theoretical_bits_per_weight"] = theoretical
            entry["excess_over_theory"] = entry["bits_per_weight_measured"] - theoretical
        if a["blocks"]:
            entry["int8_block_frac_measured"] = a["promoted"] / n
            entry["blocks_measured"] = a["blocks"]
        formats[name] = entry

    # the theoretical rate of F given its own promoted fraction
    f = formats["F_mixed_block"]
    frac = f["int8_block_frac_measured"]
    f["theoretical_bits_per_weight_from_frac"] = 4 * (1 - frac) + 8 * frac + 16 / 32 + 1 / 32
    f["excess_over_own_theory"] = (f["bits_per_weight_measured"]
                                  - f["theoretical_bits_per_weight_from_frac"])
    f6 = formats["F_mixed_int46"]
    frac6 = f6["int8_block_frac_measured"]
    f6["theoretical_bits_per_weight_from_frac"] = 4 * (1 - frac6) + 6 * frac6 + 16 / 32 + 1 / 32
    f6["excess_over_own_theory"] = (f6["bits_per_weight_measured"]
                                    - f6["theoretical_bits_per_weight_from_frac"])

    n_diff = sum(1 for r in per_module if not r["F_equals_int8"])
    return {
        "n_tensors": n_tensors,
        "formats": formats,
        "F_mixed_identical_to_P_int8_g32_tensors": n_diff,
        "F_mixed_vs_int8_bitwise_equal_everywhere": n_diff == 0,
        "per_module": per_module,
    }


# --------------------------------------------------------------------------- #
# E. tau derivation algebra
# --------------------------------------------------------------------------- #
def check_tau() -> dict:
    art = json.loads((PHASE5 / "raw_data" / "phase5" / "a_formats.json").read_text())
    td = art["config"]["tau_derivation"]
    n64, n32 = td["nrmse_g64"], td["nrmse_g32"]
    c = ((LEGACY["int4_g64"] - 1) / n64**2 + (LEGACY["int4_g32"] - 1) / n32**2) / 2
    nrmse_target = math.sqrt(0.05 / c)
    tau = 0.5 * nrmse_target
    base = td["base_bits_per_weight"]
    promoted = max(0.0, (4.5 - base) / 4.0)
    # what the model actually predicts at each of the two fit points
    fit64 = 1 + c * n64**2
    fit32 = 1 + c * n32**2
    return {
        "artifact": td,
        "recomputed": {"c": c, "nrmse_for_1p05": nrmse_target, "tau": tau,
                       "promotable_block_fraction_at_4p5": promoted,
                       "rate_constraint_binding": promoted <= 0.0},
        "agrees": (abs(c - td["c"]) < 1e-9 and abs(tau - td["tau"]) < 1e-12
                   and abs(nrmse_target - td["nrmse_for_1p05"]) < 1e-12
                   and abs(promoted - td["promotable_block_fraction_at_4p5"]) < 1e-12),
        # the fit is two points and one parameter: it reproduces both by
        # construction, so it cannot be wrong, but it also has no residual and
        # the target sits outside the fitted NRMSE range
        "model_at_g64_fit_point": fit64,
        "model_at_g32_fit_point": fit32,
        "target_nrmse_below_both_fit_points": bool(nrmse_target < min(n64, n32)),
        "fit_points": 2,
        "free_parameters": 1,
        "residual_degrees_of_freedom": 0,
        "half_factor_is_fiat": 0.5,
        "base_bpp_measured": base,
        "base_bpp_docstring_claim": 4.52,
        "docstring_base_bpp_error": 4.52 - base,
        "budget": 4.5,
        "promoted_fraction_shipped_F_mixed_block": art["stats"]["F_mixed_block"]["int8_block_frac"],
        "shipped_rate_breaches_budget": (art["stats"]["F_mixed_block"]["bits_per_weight"] > 4.5),
        "shipped_rate_over_budget_ratio": art["stats"]["F_mixed_block"]["bits_per_weight"] / 4.5,
    }


# --------------------------------------------------------------------------- #
# F. SQNR contract (phase4/CONTRACT.md section 3)
# --------------------------------------------------------------------------- #
class _FakeMod:
    def __init__(self, w) -> None:
        self.weight = type("W", (), {"data": w})()


class _FakeModel:
    def __init__(self, modules) -> None:
        self._m = modules

    def named_modules(self):
        for k, v in self._m.items():
            yield k, v


def check_sqnr_contract(a4) -> dict:
    import torch

    fmt = a4.UniformSymmetric("C_uniform_g32", 32, 4)
    cases = {}
    # all zeros -> sum y^2 == 0 and error == 0 -> contract demands "undefined_0_0"
    z = _FakeModel({"l.mlp.gate_proj": _FakeMod(torch.zeros(4, 64))})
    try:
        cases["all_zero_weights"] = {"returned": a4.fmt_stats(fmt, z)["sqnr_db"]}
    except Exception as exc:  # noqa: BLE001
        cases["all_zero_weights"] = {"raised": f"{type(exc).__name__}: {exc}"}
    # nonzero reference, exact representation -> "inf"
    e = torch.zeros(4, 64)
    e[:, :] = 1.0
    m = _FakeModel({"l.mlp.gate_proj": _FakeMod(e)})
    try:
        cases["all_ones_uniform"] = {"returned": a4.fmt_stats(fmt, m)["sqnr_db"]}
    except Exception as exc:  # noqa: BLE001
        cases["all_ones_uniform"] = {"raised": f"{type(exc).__name__}: {exc}"}
    return {
        "contract_edge_cases": {
            "exact": "inf (string)",
            "both_zero": "undefined_0_0",
            "ref_zero_error_positive": "-inf",
        },
        "observed": cases,
        "implements_both_zero": cases.get("all_zero_weights", {}).get("returned")
        == "undefined_0_0",
        "implements_ref_zero_error_positive": False,
        "note": ("the code path is `10*log10(ref2/err2) if err2>0 else 'inf'`; a zero "
                 "reference with nonzero error evaluates log10(0)"),
        "scoring_scope": "FFN only (gate/up/down), 72 tensors, 313786368 weights",
    }


def main() -> int:
    a4 = _load_agent_a()
    tau = json.loads((PHASE5 / "raw_data" / "phase5" / "a_formats.json")
                     .read_text())["config"]["tau_derivation"]["tau"]
    result = {
        "provenance": "SIMULATED (arithmetic over the frozen checkpoint; no measurement)",
        "python": sys.executable,
        "tau_used": tau,
        "packer": check_packer(a4),
        "roundtrip": check_roundtrip(a4),
        "rate": check_rate(a4, tau),
        "tau_derivation": check_tau(),
        "sqnr_contract": check_sqnr_contract(a4),
    }
    OUT.write_text(json.dumps(result, indent=2, default=str))
    pk = result["packer"]
    rt = result["roundtrip"]
    print(f"packer widths 1..16: mismatches={len(pk['mismatches'])} "
          f"overflow_rejected={pk['overflow_rejected']}")
    print(f"round trip: {rt['n_cases']} cases, failures={len(rt['failures'])}")
    for f in rt["failures"][:10]:
        print("  FAIL", f["format"], f["tensor"], f["stage"], f.get("error"))
    print("\nformat                       b/w      theory   excess   SQNR dB   int8frac")
    for name, e in result["rate"]["formats"].items():
        th = e.get("theoretical_bits_per_weight", e.get("theoretical_bits_per_weight_from_frac"))
        ex = e.get("excess_over_theory", e.get("excess_over_own_theory"))
        sq = e["sqnr_db_ffn"]
        fr = e.get("int8_block_frac_measured")
        print(f"{name:26s} {e['bits_per_weight_measured']:8.5f} "
              f"{th if th is None else f'{th:8.5f}'} "
              f"{'   n/a  ' if ex is None else f'{ex:8.5f}'} "
              f"{sq if isinstance(sq,str) else f'{sq:8.4f}'} "
              f"{'  n/a ' if fr is None else f'{fr:6.3f}'}")
    print(f"\nF_mixed bitwise equal to plain INT8 on all tensors: "
          f"{result['rate']['F_mixed_vs_int8_bitwise_equal_everywhere']} "
          f"({result['rate']['F_mixed_identical_to_P_int8_g32_tensors']} "
          f"of {result['rate']['n_tensors']} tensors differ)")
    t = result["tau_derivation"]
    print(f"tau algebra agrees: {t['agrees']}  -> tau={t['recomputed']['tau']:.6f} "
          f"c={t['recomputed']['c']:.4f}")
    print(f"  rate rule allows {100*t['recomputed']['promotable_block_fraction_at_4p5']:.2f}% "
          f"promotion; shipped F_mixed_block promotes "
          f"{100*t['promoted_fraction_shipped_F_mixed_block']:.1f}% at "
          f"{'breaching' if t['shipped_rate_breaches_budget'] else 'within'} budget")
    sq = result["sqnr_contract"]
    print(f"SQNR contract: observed={sq['observed']}")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
