"""Correctness tests for the Phase-5 Phase-A quantisation codecs.

Run with:
    /home/meth/norn/py -m pytest tests/phase5/test_agent_a_quant.py -q

These tests exist because a quantisation study fails silently in a handful of
well-known ways, and each test below closes one of them:

  * the "bits per weight" number is a marketing figure rather than the packed
    size  ->  test_metadata_overhead_matches_packed_size
  * the error is measured on a tensor that was never quantised
    ->  test_error_is_measured_on_the_quantised_tensor
  * pack/unpack loses representable values, so the codec silently clips
    ->  test_roundtrip_exhaustive_*, test_roundtrip_real_weights
  * the scale/zero-point path does not reproduce the dequantised tensor
    ->  test_scale_reproduces_dequantised_tensor
  * NaN/Inf weights produce nonsense instead of an error
    ->  test_nonfinite_rejected
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve()
PHASE5 = HERE.parents[2]
sys.path.insert(0, str(PHASE5 / "scripts" / "phase5"))

import agent_a_quant as A  # noqa: E402

SEED = 20261113

#: Every format the study reports, at its default parameters.
FORMATS = A.build_formats(None)

#: Smallest shape divisible by every group size in the study (128, 64, 32).
SMALL = (8, 128)


def _rng(seed=SEED):
    return np.random.default_rng(seed)


# --------------------------------------------------------------------------- #
# Bit packing
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("width", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 32])
def test_pack_unpack_roundtrip_all_widths(width):
    """Every representable code survives pack -> unpack for every code width."""
    n_codes = 1 << width
    # exhaustive when the space is small, else a full sweep of the corners plus
    # a dense random sample
    if n_codes <= 4096:
        vals = np.arange(n_codes, dtype=np.uint64)
    else:
        vals = np.unique(np.concatenate([
            np.array([0, 1, n_codes - 2, n_codes - 1], dtype=np.uint64),
            _rng().integers(0, n_codes, size=4096).astype(np.uint64),
        ]))
    buf = A.pack_fixed(vals, width)
    assert len(buf) == (vals.size * width + 7) // 8
    back = A.unpack_fixed(buf, width, vals.size)
    np.testing.assert_array_equal(back, vals)


@pytest.mark.parametrize("width", [1, 3, 4, 6, 7])
def test_pack_rejects_overflow(width):
    with pytest.raises(ValueError):
        A.pack_fixed(np.array([1 << width], dtype=np.uint64), width)


def test_pack_counts_padding_in_size():
    """The final partial byte is part of the packed size and must be counted."""
    buf = A.pack_fixed(np.array([1, 0, 1], dtype=np.uint64), 1)
    assert len(buf) == 1  # 3 bits -> 1 byte, and 8*1/3 bits/weight is the honest number


def test_fp16_roundtrip():
    # every value here is exactly representable in binary16, so equality is the
    # correct assertion; 6.103515625e-05 is the smallest normal (2**-14)
    x = np.array([0.0, -0.0, 1.0, -1.0, 65504.0, 6.103515625e-05], dtype=np.float64)
    np.testing.assert_array_equal(A.unpack_fp16(A.pack_fp16(x), x.size), x)


# --------------------------------------------------------------------------- #
# Round-trip exactness on representable values
# --------------------------------------------------------------------------- #
def test_roundtrip_exhaustive_small_tensor():
    """decode(encode(x)) must be exactly reproducible, and a fixed point where the
    format's selection step depends only on values it preserves.

    Two distinct properties, tested separately because they can fail separately:

    * determinism -- encoding the same tensor twice gives identical bytes. This
      fails when the encoder reads global state or iterates a set.
    * idempotency -- encode(decode(x)) == encode(x). This fails when the encoder
      computes one thing and the decoder another (the classic asym /
      superblock sign-and-bias bug).

    Idempotency is *not* expected for one format family, and its absence is a
    documented property rather than a defect:
      - G_outlier_*: the outlier positions are overwritten with ordinary body
        codes, so re-encoding a decoded row selects the next-largest weights as
        outliers instead. Since encoding happens once, on real weights, this is
        harmless; the reconstruction formula is tested independently.
    """
    w = _rng().standard_normal(SMALL) * 0.02
    for fmt in FORMATS:
        if fmt.name.startswith("F_"):
            continue  # mixed format: see the dedicated test below
        e1 = fmt.encode(w)
        d1 = fmt.decode(e1.payload)
        assert e1.payload == fmt.encode(w).payload, f"{fmt.name}: encode is not deterministic"
        np.testing.assert_array_equal(
            fmt.decode(e1.payload), d1, err_msg=f"{fmt.name}: decode is not deterministic"
        )
        if fmt.name.startswith("G_"):
            continue
        e2 = fmt.encode(d1)
        d2 = fmt.decode(e2.payload)
        np.testing.assert_array_equal(
            d2, d1, err_msg=f"{fmt.name}: decode(encode(decode(x))) != decode(x)"
        )
        assert e2.payload == e1.payload, f"{fmt.name}: encode is not idempotent"


def test_roundtrip_extreme_values():
    """Negatives, zeros, +-qmax and constants must all survive."""
    rows, cols = 8, 128
    cases = {
        "zeros": np.zeros((rows, cols)),
        "all_negative": -np.ones((rows, cols)),
        "all_positive": np.ones((rows, cols)),
        "pm_max": np.tile(np.array([1.0, -1.0] * (cols // 2)), (rows, 1)),
        "one_hot": np.eye(cols)[:rows],
        "tiny": np.full((rows, cols), 1e-30),
        "huge": np.full((rows, cols), 1e4),  # large but inside fp16's range
        "alternating": np.tile(np.array([0.0, -1e-3] * (cols // 2)), (rows, 1)),
    }
    for name, w in cases.items():
        for fmt in FORMATS:
            if fmt.name.startswith("F_"):
                continue
            enc = fmt.encode(w)
            out = fmt.decode(enc.payload)
            assert out.shape == w.shape
            assert np.all(np.isfinite(out)), f"{fmt.name}/{name}: non-finite output"
            assert enc.n_bytes == len(enc.payload)


def test_fp16_scale_overflow_is_rejected_not_silently_infinite():
    """A scale too large for binary16 must raise, not become +inf.

    fp16 tops out at 65504; a weight of 1e20 would produce an infinite
    dequantised tensor while the codec reported success.
    """
    w = np.tile(np.array([0.0, 1e20] * 64), (4, 1))
    for fmt in FORMATS:
        with pytest.raises(ValueError, match="fp16"):
            fmt.encode(w)


def test_fp16_scale_underflow_does_not_divide_by_zero():
    """A subnormal-scale group must not become inf/NaN or inflate.

    Regression: ``_fp16`` used to let a scale smaller than the fp16 subnormal
    range round to 0.0. The Lloyd codec then computed ``w / 0`` = inf, and
    ``argmin`` over inf picked code 0 for every weight in the group, so the whole
    group decoded to zero *while every code was arbitrary*. Mapping weights of
    1e-42 to zero is legitimate (they sit far below any grid); producing a
    non-finite intermediate is not.
    """
    tiny = 1e-42  # below fp16's smallest positive subnormal (~5.96e-8)
    w = np.full((4, 128), tiny)
    w[:, ::2] = -tiny
    for fmt in FORMATS:
        enc = fmt.encode(w)
        q = fmt.decode(enc.payload)
        assert np.all(np.isfinite(q)), f"{fmt.name}: non-finite decode"
        # nothing may be inflated: a group of sub-grid weights reconstructs to a
        # value no larger than the grid step that represents it.
        assert np.abs(q).max() <= 1e-6, (
            f"{fmt.name}: subnormal weights inflated to {np.abs(q).max():.3e}")


def test_roundtrip_real_weights():
    """Real FFN tensors, including the partial superblock at the end of a row.

    Two codecs are not fixed points by construction, for two different reasons,
    and both are checked here rather than exempted silently:

    * ``G_outlier_*`` overwrites the outlier positions with ordinary body codes
      on decode, so re-encoding a decoded row selects the *next*-largest weights
      as outliers instead.
    * ``F_mixed_*`` picks its INT4/INT8 flag by comparing a block's error to a
      threshold, so a block sitting within an ulp of tau flips when the input is
      perturbed by its own quantisation error.

    Neither matters, because encoding happens once, on real weights.  The F case
    is asserted to be a *boundary* effect: only a handful of blocks may differ.
    """
    common = A._import_common()
    L = common.load_model()
    names = [n for n, _ in A.ffn_modules(L.model)]
    picked = [names[0], names[2], names[-1]]
    for name in picked:
        mod = dict(A.ffn_modules(L.model))[name]
        w = mod.weight.data.float().numpy()
        for fmt in FORMATS:
            enc = fmt.encode(w)
            out = fmt.decode(enc.payload)
            assert out.shape == w.shape, f"{fmt.name}: shape"
            assert np.all(np.isfinite(out)), f"{fmt.name}: non-finite"
            assert enc.bits_per_weight < 12.0, f"{fmt.name}: implausible b/w"
            if fmt.name.startswith("G_"):
                continue
            e2 = fmt.encode(out)
            again = fmt.decode(e2.payload)
            if fmt.name.startswith("F_"):
                blk = fmt.block
                n_blk = out.size // blk
                bad = np.flatnonzero(
                    (out.reshape(-1, blk) != again.reshape(-1, blk)).any(axis=1)
                )
                assert bad.size <= max(2, int(1e-4 * n_blk)), (
                    f"{fmt.name}/{name}: {bad.size}/{n_blk} blocks are not fixed "
                    "points; that is more than a tau-boundary effect"
                )
                continue
            np.testing.assert_array_equal(
                again, out,
                err_msg=f"{fmt.name}/{name}: not idempotent on real weights",
            )


# --------------------------------------------------------------------------- #
# Metadata accounting: reported bits/weight is the packed size
# --------------------------------------------------------------------------- #
def _body_bits(enc: A.Encoded) -> int:
    """Payload bits after the JSON header, i.e. the part the per-format algebra covers."""
    _, off = A._unframe(enc.payload)
    return 8 * (enc.n_bytes - off)


def _header_bits(enc: A.Encoded) -> int:
    _, off = A._unframe(enc.payload)
    return 8 * off


def test_metadata_overhead_matches_packed_size():
    """bits/weight must equal 8*len(payload)/n_weights, and the metadata must add up.

    For every format the payload decomposes into codes plus metadata.  The test
    recomputes the metadata bits analytically from the format parameters and
    requires the packed size to match within byte-padding only -- so a format
    that forgets to charge for its zero-points or indices fails here.  The JSON
    header is real metadata too, so it is measured rather than waived; a second
    assertion proves it is a constant that amortises away on real tensors.
    """
    rows, cols = 4, 384  # 384 = 12*32 = 6*64 = 3*128, and 1.5 superblocks
    n = rows * cols
    w = _rng().standard_normal((rows, cols)) * 0.02

    for fmt in FORMATS:
        enc = fmt.encode(w)
        assert enc.n_weights == n
        assert enc.bits_per_weight == pytest.approx(8.0 * enc.n_bytes / n)
        header, _ = A._unframe(enc.payload)
        payload_bits = _body_bits(enc)

        if isinstance(fmt, A.UniformSymmetric):
            ngroups = n // fmt.group
            meta = 16 * ngroups
            codes = fmt.bits * n
        elif isinstance(fmt, A.AsymmetricGroup):
            ngroups = n // fmt.group
            meta = 16 * ngroups + fmt.bits * ngroups  # scale + zero point
            codes = fmt.bits * n
        elif isinstance(fmt, A.Superblock):
            n_sub = n // fmt.SUB
            n_sb = (cols // fmt.SUB + 7) // 8 * rows
            codes = 4 * n
            if fmt.fp16_scales:
                # no superblock step `d` is stored: the sub-scale is the fp16 value
                meta = 16 * n_sb + 16 * n_sub + 4 * n_sub  # dmin, strue, m6
            else:
                meta = 32 * n_sb + 10 * n_sub  # fp16 d + fp16 dmin + 6-bit s + 4-bit min
        elif isinstance(fmt, A.LloydGroup):
            ngroups = n // fmt.group
            meta = 16 * ngroups + 16 * fmt.LEVELS  # per-group scale + global codebook
            codes = 4 * n
        elif isinstance(fmt, A.MixedBlock):
            nb = n // fmt.block
            n8 = int(header["n_int8_blocks"])
            n4 = nb - n8
            meta = 16 * nb + nb  # fp16 scale + flag bit per block
            codes = 4 * fmt.block * n4 + fmt.hi_bits * fmt.block * n8
        elif isinstance(fmt, A.OutlierAware):
            ngroups = n // fmt.group
            meta = 16 * ngroups + 16 * rows + rows * fmt.k * (header["index_bits"] + 8)
            codes = 4 * n
        else:  # pragma: no cover
            pytest.fail(f"no accounting rule for {fmt.name}")

        counted = meta + codes
        assert payload_bits >= counted, (
            f"{fmt.name}: body {payload_bits} bits < accounted {counted} bits"
        )
        overhead = payload_bits - counted
        # each pack_fixed() call pads to a byte boundary: <= 7 bits per segment
        assert overhead <= 64, (
            f"{fmt.name}: {overhead} unaccounted body bits "
            f"(payload {payload_bits}, accounted {counted}) -- metadata is being "
            "stored without being charged for"
        )
        assert _header_bits(enc) <= 4096, f"{fmt.name}: header unexpectedly large"

    # the header must be a constant cost, so that it is negligible on real tensors
    big = _rng().standard_normal((128, 4864)) * 0.02
    for fmt in FORMATS:
        enc = fmt.encode(big)
        frac = _header_bits(enc) / (8 * enc.n_bytes)
        assert frac < 1e-3, f"{fmt.name}: header is {frac:.4%} of the payload"


def test_bits_per_weight_is_not_understated():
    """A stronger, size-only version: the reported b/w must exceed the code width."""
    rows, cols = 4, 384
    w = _rng().standard_normal((rows, cols)) * 0.02
    for fmt in FORMATS:
        enc = fmt.encode(w)
        code_bits = getattr(fmt, "bits", 4)
        assert enc.bits_per_weight > code_bits, (
            f"{fmt.name}: {enc.bits_per_weight} b/w <= {code_bits} code bits, "
            "so metadata was not counted"
        )


def test_every_format_has_a_published_spec():
    """The report quotes FORMAT_SPECS verbatim, so every scored format needs one.

    Regression guard: ``F_mixed_int46`` and the ``G_outlier_k*`` family are
    registered under names that are not literal keys, and a ``dict.get`` with a
    fallback silently handed them the wrong description.
    """
    for fmt in A.build_formats(None):
        spec = A.spec_for(fmt.name)
        assert set(spec) == {
            "description", "rounding", "signed", "reconstruction",
            "representable_range", "metadata",
        }, f"{fmt.name}: incomplete spec {sorted(spec)}"
        assert spec["reconstruction"].strip(), f"{fmt.name}: empty reconstruction"


# --------------------------------------------------------------------------- #
# The dequantised tensor really is what the metadata reproduces
# --------------------------------------------------------------------------- #
def test_scale_reproduces_dequantised_tensor():
    """Decoding a hand-built payload reproduces the intended tensor exactly.

    This bypasses the encoder: it packs known codes and known scales and checks
    the decoder's arithmetic, so a decoder bug cannot hide behind a matching
    encoder bug.
    """
    # --- symmetric: published q and s -> w_hat = s*q ---
    # the scale is stored as fp16, so the reconstruction uses the *rounded* scale,
    # not the real-valued one: this is the difference between a codec that works
    # and one that "works" only in float64.
    q = np.array([[-7, -2, 0, 1, 7, 0, 0, 0]], dtype=np.int64)
    ww = q.astype(np.float64) * 0.42857142857142855
    fmt = A.UniformSymmetric("t", 8, 4)
    enc = fmt.encode(ww)
    h, off = A._unframe(enc.payload)
    ng = h["n_groups"]
    s16 = A.unpack_fp16(enc.payload[off : off + 2 * ng], ng)
    codes = A.unpack_fixed(enc.payload[off + 2 * ng :], 4, ng * 8).astype(np.int64)
    codes = np.where(codes >= 8, codes - 16, codes).reshape(ng, 8)
    manual = (s16[:, None] * codes).reshape(1, 8)
    np.testing.assert_array_equal(fmt.decode(enc.payload), manual)
    # amax is +-3.0, so the step is 3/7; fp16 rounds it in the 4th digit
    assert s16[0] == pytest.approx(3.0 / 7.0, rel=3e-4)
    np.testing.assert_allclose(manual, ww, atol=1e-3)

    # --- asymmetric: w_hat = s*(q - z) with a known zero point ---
    g = np.array([[0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75]])
    fmt = A.AsymmetricGroup("t", 8, 4)
    enc = fmt.encode(g)
    h, off = A._unframe(enc.payload)
    ng = h["n_groups"]
    sdt = A.unpack_fp16(enc.payload[off : off + 2 * ng], ng)
    off += 2 * ng
    zp = A.unpack_fixed(enc.payload[off : off + (ng * 4 + 7) // 8], 4, ng).astype(np.int64)
    off += (ng * 4 + 7) // 8
    codes = A.unpack_fixed(enc.payload[off:], 4, ng * 8).astype(np.int64).reshape(ng, 8)
    manual = (sdt[:, None] * (codes - zp[:, None])).reshape(1, 8)
    np.testing.assert_allclose(fmt.decode(enc.payload), manual, rtol=0, atol=0)
    assert int(zp[0]) == 0  # min is 0, so the zero point lands on 0


def test_error_is_measured_on_the_quantised_tensor():
    """fmt_stats must compare the *decoded payload*, not the input.

    Guard: quantisation must actually change the tensor, and the measured error
    must be reproducible from `decode(encode(x))` alone.
    """
    rows, cols = 64, 896
    w = _rng().standard_normal((rows, cols)) * 0.02
    for fmt in FORMATS:
        enc = fmt.encode(w)
        dec = fmt.decode(enc.payload)
        assert not np.array_equal(dec, w), f"{fmt.name}: quantiser is a no-op"
        err = float(np.sum((dec - w) ** 2))
        assert err > 0, f"{fmt.name}: measured zero error on a quantised tensor"
        # the same error, recomputed independently
        err2 = float(np.sum((np.asarray(dec, dtype=np.float64) - w) ** 2))
        assert err == pytest.approx(err2, rel=1e-12)


def test_quantiser_is_lossy_at_advertised_rate():
    """A lower code width must not beat a higher one on the same tensor.

    Sanity check against the classic failure of comparing a quantised model
    against a differently-windowed baseline: within one family, INT4 must be
    worse in weight space than INT8.
    """
    w = _rng().standard_normal((64, 896)) * 0.02
    int4 = A.UniformSymmetric("g32_4", 32, 4)
    int8 = A.UniformSymmetric("g32_8", 32, 8)
    e4 = np.linalg.norm(int4.decode(int4.encode(w).payload) - w)
    e8 = np.linalg.norm(int8.decode(int8.encode(w).payload) - w)
    assert e8 < e4, "INT8 is not more accurate than INT4 -- measurement is broken"
    assert int8.encode(w).bits_per_weight > int4.encode(w).bits_per_weight


# --------------------------------------------------------------------------- #
# Non-finite input
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_rejected(bad):
    w = _rng().standard_normal((4, 64)) * 0.02
    w[1, 3] = bad
    for fmt in FORMATS:
        with pytest.raises(ValueError, match="non-finite"):
            fmt.encode(w)


# --------------------------------------------------------------------------- #
# Format-specific properties
# --------------------------------------------------------------------------- #
def test_mixed_block_flag_is_consistent():
    """The stored flag must match the encoder's own decision, and b/w must follow it."""
    w = _rng().standard_normal((32, 512)) * 0.02
    for tau in (0.0, 0.03, 0.06, 0.10, 1.0):
        fmt = A.MixedBlock("m", 32, tau)
        enc = fmt.encode(w)
        h, _ = A._unframe(enc.payload)
        nb = h["n_blocks"]
        if tau <= 0.0:
            assert h["n_int8_blocks"] == nb, "tau=0 must promote every block"
        if tau >= 1.0:
            assert h["n_int8_blocks"] == 0, "tau=1 must promote no block"
        # b/w is monotone in the promoted fraction; compare against the body bits
        # so the fixed JSON header (which does not scale with the tensor) is not
        # mistaken for per-weight metadata
        nb8 = h["n_int8_blocks"]
        expected = (16 * nb + nb + 4 * 32 * (nb - nb8) + fmt.hi_bits * 32 * nb8)
        assert _body_bits(enc) == pytest.approx(expected, abs=32)


def test_outlier_indices_are_valid_and_distinct():
    w = _rng().standard_normal((16, 896)) * 0.02
    w[3, 700] = 50 * w.std()  # a genuine outlier
    for k in (1, 2, 4, 8):
        fmt = A.OutlierAware(f"o{k}", k)
        enc = fmt.encode(w)
        h, off = A._unframe(enc.payload)
        ng = h["n_groups"]
        off += 2 * ng + (4 * w.size + 7) // 8 + 2 * w.shape[0]
        ib = h["index_bits"]
        nbytes = (w.shape[0] * k * ib + 7) // 8
        idx = A.unpack_fixed(enc.payload[off : off + nbytes], ib,
                             w.shape[0] * k).astype(np.int64).reshape(w.shape[0], k)
        assert idx.max() < w.shape[1], "index out of range"
        for r in range(w.shape[0]):
            assert len(set(idx[r].tolist())) == k, "duplicate indices in a row"
        if k >= 1:
            assert 700 in idx[3].tolist(), "the planted outlier was not captured"


def test_superblock_partial_block_is_handled():
    """896 is not a multiple of 256: the trailing partial superblock must work."""
    for cols in (128, 384, 896, 1024):
        w = _rng().standard_normal((8, cols)) * 0.02
        fmt = A.Superblock("sb")
        enc = fmt.encode(w)
        out = fmt.decode(enc.payload)
        assert out.shape == w.shape
        assert np.all(np.isfinite(out))
        # lossless-ish for this format: it must be far better than 3-bit noise
        nrmse = np.linalg.norm(out - w) / np.linalg.norm(w)
        assert nrmse < 0.2, f"cols={cols}: nrmse {nrmse} is implausible for 4-bit weights"


def test_superblock_quantised_scale_is_what_decodes():
    """The sub-scale the decoder uses is the 6-bit one, not the true one."""
    w = _rng().standard_normal((4, 256)) * 0.02
    fmt = A.Superblock("sb")
    enc = fmt.encode(w)
    h, off = A._unframe(enc.payload)
    n_sb, n_sub = h["n_sb"], h["n_sub"]
    d = A.unpack_fp16(enc.payload[off : off + 2 * n_sb], n_sb)
    off += 2 * n_sb
    dmin = A.unpack_fp16(enc.payload[off : off + 2 * n_sb], n_sb)
    off += 2 * n_sb
    s6 = A.unpack_fixed(enc.payload[off : off + (n_sub * 6 + 7) // 8], 6, n_sub)
    off += (n_sub * 6 + 7) // 8
    m6 = A.unpack_fixed(enc.payload[off : off + (n_sub * 4 + 7) // 8], 4, n_sub)
    off += (n_sub * 4 + 7) // 8
    q = A.unpack_fixed(enc.payload[off:], 4, 4 * 256).astype(np.int64).reshape(-1, 32)
    sb_of = np.repeat(np.arange(n_sb), 8)[:n_sub]
    shat = d[sb_of] * s6
    mhat = -dmin[sb_of] * m6
    manual = (q * shat[:, None] + mhat[:, None]).reshape(4, 256)
    np.testing.assert_allclose(fmt.decode(enc.payload), manual, rtol=0, atol=1e-6)


# --------------------------------------------------------------------------- #
# Statistics helpers
# --------------------------------------------------------------------------- #
def test_bootstrap_ci_is_deterministic_and_contains_point_estimate():
    a = _rng(1).normal(2.96, 0.02, 20)
    b = _rng(2).normal(2.961, 0.02, 20)
    lo, hi = A.bootstrap_ratio_ci(a, b, n_boot=500, seed=7)
    lo2, hi2 = A.bootstrap_ratio_ci(a, b, n_boot=500, seed=7)
    assert (lo, hi) == (lo2, hi2), "bootstrap is not seeded"
    assert lo < hi
    point = float(np.exp(np.mean(a - b)))
    assert lo - 1e-9 <= point <= hi + 1e-9


def test_bootstrap_ci_rejects_mismatched_windows():
    with pytest.raises(ValueError):
        A.bootstrap_ratio_ci(np.zeros(20), np.zeros(19), n_boot=10)


def test_window_sets_are_disjoint_and_typed():
    common = A._import_common()
    ids = np.arange(300_000, dtype=np.int64)
    sets = A.window_sets(ids, 20)
    assert set(sets) == {"region1", "region2"}
    for r, chunks in sets.items():
        assert len(chunks) == 20
        assert all(c.shape == (512,) for c in chunks)
    r1 = np.concatenate(sets["region1"])
    r2 = np.concatenate(sets["region2"])
    assert r1.shape == r2.shape == (10_240,)
    assert r1.min() >= 0 and r2.max() < ids.size
    assert not np.array_equal(r1, r2), "the two regions must differ"
    assert A.set_fingerprint(sets["region1"]) == A.set_fingerprint(sets["region1"])
    assert A.set_fingerprint(sets["region1"]) != A.set_fingerprint(sets["region2"])


# --------------------------------------------------------------------------- #
# The Gate-1 measurement path
# --------------------------------------------------------------------------- #
def test_weight_overwrite_restores_originals():
    """QuantizedFFN must restore bit-identical fp32 weights, even on exception."""
    common = A._import_common()
    L = common.load_model()
    mods = dict(A.ffn_modules(L.model))
    before = {n: m.weight.data.clone() for n, m in mods.items()}
    fmt = A.build_formats(["C_uniform_g32"])[0]

    with A.QuantizedFFN(L.model, fmt) as q:
        changed = 0
        for n, m in mods.items():
            assert not np.array_equal(m.weight.data.numpy(), before[n].numpy())
            changed += 1
        assert changed == len(mods)
        assert q.bpp_measured > 4.0
    for n, m in mods.items():
        np.testing.assert_array_equal(m.weight.data.numpy(), before[n].numpy())

    # and on a raised exception
    with pytest.raises(RuntimeError):
        with A.QuantizedFFN(L.model, fmt):
            raise RuntimeError("boom")
    for n, m in mods.items():
        np.testing.assert_array_equal(m.weight.data.numpy(), before[n].numpy())


def test_forward_is_unmodified():
    """The forward pass must see the quantised weights, not the fp32 ones."""
    common = A._import_common()
    L = common.load_model()
    import torch

    ids = np.asarray(common.windows(L.ids, 1)[0])[None, :]
    with torch.no_grad():
        base = L.model(input_ids=torch.from_numpy(ids.astype(np.int64))).logits.clone()
    fmt = A.UniformSymmetric("coarse", 32, 2)  # deliberately brutal
    with A.QuantizedFFN(L.model, fmt):
        with torch.no_grad():
            out = L.model(input_ids=torch.from_numpy(ids.astype(np.int64))).logits.clone()
    assert not torch.allclose(base, out), "circuit: quantised weights had no effect"
    with torch.no_grad():
        again = L.model(input_ids=torch.from_numpy(ids.astype(np.int64))).logits.clone()
    assert torch.allclose(base, again), "weights were not restored exactly"


def test_ffn_modules_cover_all_three_projections():
    common = A._import_common()
    L = common.load_model()
    names = [n for n, _ in A.ffn_modules(L.model)]
    assert len(names) == 24 * 3
    for short in A.FFN_SHORT:
        assert sum(n.endswith(short) for n in names) == 24


# --------------------------------------------------------------------------- #
# Artefact assembly
# --------------------------------------------------------------------------- #
def _fake_source(path: Path, fmt: str, *, seed: int = A.SEED,
                 windows: int = 20, base: float = 2.9) -> Path:
    """A minimal per-format result file, shaped like the real one."""
    import json

    row = {
        "format": fmt, "region": "region1", "windows": windows,
        "ppl": 20.0, "ppl_ratio": 20.0 / 19.0, "ci95": [1.0, 1.1],
        "nll": 3.0, "n_tokens": 511 * windows, "bits_per_weight": 4.5,
        "sqnr_db": 19.0, "nrmse": 0.1,
        "clipping": {"frac_at_qmax": 0.0, "frac_saturated": 0.0},
        "packed_bytes": 1, "provenance": "SIMULATED",
    }
    boom = {"provenance": "SIMULATED",
            "config": {"seed": seed, "windows_per_region": windows,
                       "context": A.CONTEXT, "scoring": "all but index 0"},
            "stats": {fmt: {"bits_per_weight": 4.5}},
            "rows": [row],
            "baseline": {"region1": {"per_window_mean_nll": [base] * windows}}}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(boom))
    with path.with_name("windows.jsonl").open("w") as fh:
        fh.write(json.dumps({"format": fmt, "region": "region1", "window": 0,
                             "mean_nll": 3.0}) + "\n")
    return path


def test_consolidate_keeps_one_row_per_format_region(tmp_path):
    """Merging per-format files must not duplicate or drop rows."""
    srcs = [_fake_source(tmp_path / f"f{i}" / "formats.json", name)
            for i, name in enumerate(("A_uniform_g128", "C_uniform_g32"))]
    out, jl = tmp_path / "merged.json", tmp_path / "merged.jsonl"
    d = A.consolidate(srcs, out, jl)
    assert {(r["format"], r["region"]) for r in d["rows"]} == {
        ("A_uniform_g128", "region1"), ("C_uniform_g32", "region1")}
    assert len(d["rows"]) == 2
    assert set(d["stats"]) == {"A_uniform_g128", "C_uniform_g32"}
    assert sum(1 for _ in jl.open()) == 2


def test_consolidate_refuses_mismatched_baseline(tmp_path):
    """A ratio is only meaningful against the denominator it was divided by.

    The real failure this prevents: a debugging run with different windows
    overwrote the shared fp32 cache, so rows scored against 20 windows were
    silently re-ratioed against a 2-window denominator.
    """
    a = _fake_source(tmp_path / "a" / "formats.json", "A_uniform_g128", base=2.9)
    b = _fake_source(tmp_path / "b" / "formats.json", "C_uniform_g32", base=2.5)
    with pytest.raises(SystemExit, match="fp32 baseline"):
        A.consolidate([a, b], tmp_path / "m.json", tmp_path / "m.jsonl")


def test_consolidate_refuses_mismatched_window_set(tmp_path):
    a = _fake_source(tmp_path / "a" / "formats.json", "A_uniform_g128", windows=20)
    b = _fake_source(tmp_path / "b" / "formats.json", "C_uniform_g32", windows=2)
    with pytest.raises(SystemExit, match="not comparable"):
        A.consolidate([a, b], tmp_path / "m.json", tmp_path / "m.jsonl")


def test_consolidate_refuses_mismatched_seed(tmp_path):
    a = _fake_source(tmp_path / "a" / "formats.json", "A_uniform_g128")
    b = _fake_source(tmp_path / "b" / "formats.json", "C_uniform_g32", seed=1)
    with pytest.raises(SystemExit, match="not comparable"):
        A.consolidate([a, b], tmp_path / "m.json", tmp_path / "m.jsonl")



# --------------------------------------------------------------------------- #
# Regression tests for the independent-audit findings (D07, D08, D09, D11)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("width", [16, 32])
def test_pack_fixed_multi_byte_widths_are_big_endian(width):
    """D07: the 8/16/32 fast paths must agree with the general MSB-first path.

    They used to emit little-endian bytes while the docstring promised a
    shift-register bit order. No shipped codec used width 16 or 32, so nothing
    was corrupt -- but `index_bits = ceil(log2(cols))` reaches 16 at 65,536
    columns, and the first such format would have silently written bytes no
    conforming decoder could read.
    """
    v = np.array([1, 0x1234 % (1 << width), (1 << width) - 1], dtype=np.uint64)
    packed = A.pack_fixed(v, width)
    assert np.array_equal(A.unpack_fixed(packed, width, v.size), v)
    # 0x1234 at 16 bits is the literal big-endian pair 12 34.
    if width == 16:
        assert A.pack_fixed(np.array([0x1234]), 16) == b"\x12\x34"
    # And it must equal what the general path produces for the same values.
    manual = np.packbits(
        ((v[:, None] >> np.arange(width - 1, -1, -1, dtype=np.uint64)) & 1)
        .astype(np.uint8).ravel(), bitorder="big").tobytes()
    assert packed == manual


def test_sqnr_contract_sentinels():
    """D08: the three edge cases CONTRACT.md:83-93 names, verbatim."""
    assert A.sqnr_contract(1.0, 0.0) == "inf"          # exact reconstruction
    assert A.sqnr_contract(0.0, 0.0) == "undefined_0_0"  # 0/0
    assert A.sqnr_contract(0.0, 1.0) == "-inf"         # error with no signal
    assert A.sqnr_contract(1.0, 0.5) == pytest.approx(3.0103, abs=1e-4)
    # A float inf is not valid JSON; the contract asks for a string.
    assert isinstance(A.sqnr_contract(1.0, 0.0), str)


def test_promotion_stats_measures_the_same_rule_the_format_uses():
    """D09: the promotion fraction quoted beside tau must be the real one.

    `derive_tau` used to report tau and the affordable fraction without ever
    checking what tau promoted, so it could print "0% affordable" beside a tau
    that promotes every block. That is the bug that made `F_mixed_block` a
    "mixed" INT4/INT8 format storing pure INT8.
    """
    rng = np.random.default_rng(A.SEED)
    w = (rng.standard_normal((64, 128)) * 0.02).astype(np.float32)

    err = A.block_errors(w)
    assert err.size == 64 * 128 // 32
    assert 0.0 < err.min() < err.max() < 1.0

    # A tau below the smallest block error promotes everything...
    frac_all, smallest = A.promotion_stats([w], 0.0)
    assert frac_all == pytest.approx(1.0)
    assert smallest == pytest.approx(err.min())
    # ...and one above the largest promotes nothing.
    assert A.promotion_stats([w], 1.0)[0] == pytest.approx(0.0)
    # tau exactly at the median promotes at most half (ties promote).
    med = float(np.median(err))
    assert A.promotion_stats([w], med)[0] <= 0.5 + 1e-9

    # It must agree with MixedBlock's own decision, block for block.
    for tau in (0.03, 0.08, 0.20):
        fmt = A.MixedBlock("F_probe", 32, tau)
        enc = fmt.encode(w.astype(np.float64))
        n8 = int(A._unframe(enc.payload)[0]["n_int8_blocks"])
        assert n8 / err.size == pytest.approx(A.promotion_stats([w], tau)[0])


def test_saturation_and_top_code_are_reported_separately():
    """Clipping and "landed on the end code" are different facts.

    The report's clipping section turns on the difference: a weight on the top
    code is the *intended* encoding of a group maximum (one per 32 weights is
    3.1%), while a saturated weight was clamped and lost.  Reporting the second
    as the first makes a working codec look like it is clipping, and reporting a
    constant zero for the first hides whether the levels are used at all.

    Before this test, `UniformSymmetric` reported `at_qmax_frac` from the
    *clamped* count, `OutlierAware` reported the clamped count under both names,
    `LloydGroup` called its top-code histogram "saturated", and no codec reported
    `at_qmin_frac` at all -- so the report's "at bottom code" column was a
    fabricated zero.
    """
    rng = np.random.default_rng(A.SEED)
    w = (rng.standard_normal((16, 128)) * 0.02).astype(np.float64)

    for fmt in FORMATS:
        enc = fmt.encode(w)
        meta = enc.meta
        assert "saturated_frac" in meta, f"{fmt.name}: no saturation metadata"
        assert "at_qmax_frac" in meta, f"{fmt.name}: no top-code metadata"
        assert "at_qmin_frac" in meta, f"{fmt.name}: no bottom-code metadata"
        for key in ("saturated_frac", "at_qmax_frac", "at_qmin_frac"):
            v = meta[key]
            assert isinstance(v, float) and 0.0 <= v <= 1.0, f"{fmt.name}/{key}={v}"

    # A group whose maximum is exactly representable must put one weight on the
    # top code per group without any of them being clamped.
    g = 32
    grid = (np.arange(g) - g // 2) / (g // 2)          # -1 .. +0.97, max < 1
    w2 = np.tile(grid, (4, 4))[:, :g * 4]
    enc = A.UniformSymmetric("probe", g, 4).encode(w2)
    at_top = enc.meta["at_qmax_frac"]
    assert at_top == pytest.approx(1.0 / g, rel=0.02), at_top
    assert enc.meta["saturated_frac"] < 1e-12, enc.meta["saturated_frac"]

    # A weight genuinely past the top code must saturate -- but for a
    # scale-from-max codec that is structurally impossible, and saying so is the
    # point.  The group maximum is placed on code +-qmax by construction; reaching
    # code qmax+1 would need the stored fp16 step to come out ~1/7 = 14% low when
    # fp16's relative error is 0.05%.  Assert the structural claim over a range of
    # maxima rather than pretending a clamp happens.
    for amax in (10.0, 0.0200005, 0.0173, 1e-3, 3.7):
        w3 = np.zeros((4, g))
        w3[:, 0] = amax
        w3[:, 1] = -amax
        w3[:, 2] = amax * 0.5
        enc3 = A.UniformSymmetric("probe", g, 4).encode(w3)
        assert enc3.meta["saturated_frac"] == 0.0, (amax, enc3.meta)
        # ... while the ends of the code range are still populated, so a zero here
        # is a statement about clipping and not about an unused histogram.
        assert enc3.meta["at_qmax_frac"] > 0.0, (amax, enc3.meta)
        assert enc3.meta["at_qmin_frac"] > 0.0, (amax, enc3.meta)

    # The superblock format *can* saturate, because its 6-bit sub-scale and 4-bit
    # sub-minimum are themselves quantised; that is the case the metadata exists
    # to describe.
    w5 = (rng.standard_normal((16, 256)) * 0.02).astype(np.float64)
    e = A.build_formats(["E_superblock"])[0].encode(w5)
    assert e.meta["saturated_frac"] > 0.0, e.meta
    assert e.meta["saturated_frac"] != e.meta["at_qmax_frac"], e.meta


def test_mixed_block_histogram_counts_stored_codes_not_discarded_ones():
    """The code histogram must describe the codes a decoder will actually read.

    `MixedBlock` quantises every block at both widths to decide which to keep, so
    the unused coding is still in memory when the metadata is produced.  Counting
    it reports the histogram of a coding nobody decodes -- and for
    `F_mixed_block`, which promotes 100% of its blocks at the a-priori tau, that
    discarded coding is the *only* one that was being described.  The published
    table showed `F_mixed_block` with exactly `C_uniform_g32`'s top-code fraction
    to 15 digits, which is what exposed this.

    The invariant that makes it checkable: a format that promoted every block to
    b bits must report the same histogram as a plain b-bit format on the same
    tensor, and `F_mixed_block` == `P_int8_g32` exactly at 100% promotion.
    """
    rng = np.random.default_rng(A.SEED)
    w = (rng.standard_normal((16, 256)) * 0.02).astype(np.float64)
    fm = {f.name: f for f in A.build_formats(None)}

    # 100% promotion: F_mixed_block stores 8-bit codes everywhere, so its
    # histogram must be P_int8_g32's, not C_uniform_g32's.
    f8 = fm["F_mixed_block"].encode(w)
    assert f8.meta["int8_block_frac"] == 1.0, f8.meta
    p8 = fm["P_int8_g32"].encode(w).meta
    assert f8.meta["at_qmax_frac"] == p8["at_qmax_frac"], (f8.meta, p8)
    assert f8.meta["at_qmin_frac"] == p8["at_qmin_frac"], (f8.meta, p8)

    c4 = fm["C_uniform_g32"].encode(w).meta
    assert f8.meta["at_qmax_frac"] != c4["at_qmax_frac"], (
        "F_mixed_block reports the discarded 4-bit histogram")

    # Same check for the 6-bit escape against the 6-bit probe.
    f6 = fm["F_mixed_int46"].encode(w)
    assert f6.meta["int8_block_frac"] == 1.0, f6.meta
    p6 = fm["P_uniform_g32_i6"].encode(w).meta
    assert f6.meta["at_qmax_frac"] == p6["at_qmax_frac"], (f6.meta, p6)

    # With a permissive tau no block is promoted, and the histogram must then
    # equal the plain 4-bit format's -- the other side of the same invariant.
    loose = A.MixedBlock("loose", 32, tau=1e9)
    fl = loose.encode(w)
    assert fl.meta["int8_block_frac"] == 0.0, fl.meta
    assert fl.meta["at_qmax_frac"] == c4["at_qmax_frac"], (fl.meta, c4)
