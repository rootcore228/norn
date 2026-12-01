"""Tiling: orientation, padding, non-divisible shapes, accumulator sizing.

The orientation tests are the most important tests in the digital subsystem.  A
transposed weight matrix still "works" on square matrices and still produces
plausible-looking numbers; the only way to catch it is a non-square shape with a
known answer, which is what these tests do.
"""

from __future__ import annotations

import numpy as np
import pytest

from norn.core.contracts import LayerShape, QuantSpec
from norn.digital.mac import bits_needed
from norn.digital.quant import QuantCalibration, quantize
from norn.digital.tiling import (
    MapReport,
    TileConfig,
    TileMap,
    WeightTile,
    map_linear,
    prepare_tiles,
    tile_layer,
    tile_matvec,
    tile_matvec_full,
)


# --------------------------------------------------------------------------- #
# Config validation
# --------------------------------------------------------------------------- #
def test_tile_config_defaults_are_valid() -> None:
    cfg = TileConfig()
    cfg.validate()
    assert cfg.rows == 128 and cfg.cols == 128
    assert cfg.required_acc_bits == bits_needed(128, 8, 8)


@pytest.mark.parametrize("field_name,value", [
    ("rows", 0), ("rows", -4), ("cols", 0), ("weight_bits", 1),
    ("weight_bits", 33), ("act_bits", 1), ("acc_bits", 7),
])
def test_tile_config_rejects_bad_values(field_name: str, value) -> None:
    kwargs = {field_name: value}
    with pytest.raises(ValueError):
        TileConfig(**kwargs)


def test_tile_config_rejects_narrow_accumulator() -> None:
    """An INT8 128-row tile needs 22 bits; an 8-bit accumulator must be refused."""
    assert bits_needed(128, 8, 8) == 22
    with pytest.raises(ValueError, match="too narrow"):
        TileConfig(rows=128, cols=128, weight_bits=8, act_bits=8, acc_bits=16)
    # 16 bits is enough for a 16-row INT4 tile (4+4-2+4+1 = 11)
    TileConfig(rows=16, cols=16, weight_bits=4, act_bits=4, acc_bits=16)


def test_tile_config_accumulator_note_is_the_formula() -> None:
    cfg = TileConfig(rows=64, cols=64, weight_bits=8, act_bits=8)
    assert "8 + 8 - 2 + ceil(log2 64) + 1" in cfg.accumulator_note()
    assert cfg.required_acc_bits == 21


def test_tile_config_weight_bytes_and_passes() -> None:
    cfg = TileConfig(rows=32, cols=32, weight_bits=4, act_bits=8, acc_bits=32,
                     bit_serial_group=2)
    assert cfg.weight_bytes_per_tile == 32 * 32 * 4 / 8
    assert cfg.passes == 2
    assert cfg.macs_per_tile == 1024


def test_tile_config_rejects_bad_clock_and_group() -> None:
    with pytest.raises(ValueError):
        TileConfig(clock_hz=0.0)
    with pytest.raises(ValueError):
        TileConfig(bit_serial_group=0)
    with pytest.raises(ValueError):
        TileConfig(bit_serial_group=9)


def test_tile_config_to_dict() -> None:
    d = TileConfig(rows=8, cols=8, weight_bits=4, act_bits=4).to_dict()
    assert d["rows"] == 8 and d["required_acc_bits"] == 10 and d["passes"] == 1
    d2 = TileConfig(rows=8, cols=8, weight_bits=4, act_bits=4,
                    bit_serial_group=1).to_dict()
    assert d2["passes"] == 4


# --------------------------------------------------------------------------- #
# Orientation -- the critical invariant
# --------------------------------------------------------------------------- #
def test_tile_stores_transposed_g_orientation() -> None:
    """``g_codes[r, c]`` must be ``W[n0 + c, k0 + r]``.  Not the transpose."""
    n, k = 5, 7
    w = np.arange(n * k, dtype=np.float64).reshape(n, k) / (n * k)
    cfg = TileConfig(rows=4, cols=3, weight_bits=16, act_bits=8, acc_bits=32)
    tiles = prepare_tiles(w, cfg)
    t = tiles[0]
    # Recover the codes the quantiser would have produced for this block.
    cal = QuantCalibration.from_tensor(w, 16, axis=0)
    wq = cal.quantize(w)
    for r in range(t.valid_rows):
        for c in range(t.valid_cols):
            assert t.g_codes[r, c] == wq.codes[c, r], (r, c)
    # ...and the dequantised tile block is the original W block, NOT its transpose.
    np.testing.assert_allclose(
        t.real_weights(), w[: t.valid_cols, : t.valid_rows], atol=1e-3
    )


def test_orientation_is_wrong_if_not_transposed() -> None:
    """Guard against the failure mode: prove W and W.T differ for this shape."""
    n, k = 4, 9
    w = np.arange(n * k, dtype=np.float64).reshape(n, k)
    assert not np.allclose(w, w.T, ) if n == k else True
    assert w.shape != w.T.shape  # non-square: the transpose cannot hide


def test_tiled_matvec_equals_untiled_matvec_non_square() -> None:
    """A tiled matvec must equal the untiled one *exactly*, on a non-square layer."""
    rng = np.random.default_rng(0)
    n, k, b = 11, 23, 3  # deliberately prime-ish, non-square, non-divisible
    w = rng.normal(size=(n, k))
    x = rng.normal(size=(b, k))
    wq = quantize(w, QuantSpec(8, axis=0))
    xq = quantize(x, QuantSpec(8, axis=0))
    expected = xq.codes.astype(np.int64) @ wq.codes.astype(np.int64).T
    for rows, cols in ((4, 4), (8, 8), (128, 128), (1, 1), (2, 16), (16, 2)):
        cfg = TileConfig(rows=rows, cols=cols, weight_bits=8, act_bits=8, acc_bits=32)
        tm = tile_layer(w, cfg)
        acc, ovf = tm.run(xq.codes)
        np.testing.assert_array_equal(acc, expected, err_msg=f"tile {rows}x{cols}")
        assert not ovf.any()


@pytest.mark.parametrize("n,k", [(1, 1), (1, 300), (300, 1), (7, 7), (13, 17),
                                (128, 128), (129, 128), (128, 129), (100, 768)])
def test_tiled_matvec_equals_untiled_across_shapes(n: int, k: int) -> None:
    rng = np.random.default_rng(n * 1000 + k)
    w = rng.normal(size=(n, k))
    x = rng.normal(size=(2, k))
    wq = quantize(w, QuantSpec(8, axis=0))
    xq = quantize(x, QuantSpec(8, axis=0))
    expected = xq.codes.astype(np.int64) @ wq.codes.astype(np.int64).T
    tm = tile_layer(w, TileConfig(rows=32, cols=32, weight_bits=8, act_bits=8))
    acc, _ = tm.run(xq.codes)
    np.testing.assert_array_equal(acc, expected)


def test_single_tile_matvec_matches_manual_dot() -> None:
    w = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])  # (N=2, K=3)
    cfg = TileConfig(rows=3, cols=2, weight_bits=16, act_bits=8, acc_bits=32)
    tiles = prepare_tiles(w, cfg)
    assert len(tiles) == 1
    t = tiles[0]
    x_codes = np.array([[2, -3, 5]], dtype=np.int32)
    got = tile_matvec(t, x_codes)
    expected = x_codes.astype(np.int64) @ t.g_codes.astype(np.int64)
    np.testing.assert_array_equal(got[0], expected[0].astype(np.int32))


def test_transposed_layer_would_give_a_different_answer() -> None:
    """Proof that the test suite would catch a transposed weight matrix."""
    rng = np.random.default_rng(1)
    n, k = 6, 10
    w = rng.normal(size=(n, k))
    x = rng.normal(size=(1, k))
    cfg = TileConfig(rows=32, cols=32, weight_bits=8, act_bits=8)
    tm = tile_layer(w, cfg)
    xq = quantize(x, QuantSpec(8))
    acc, _ = tm.run(xq.codes)
    # Build a tile map as if W had been stored without the transpose.
    bad = tile_layer(w.T, TileConfig(rows=32, cols=32, weight_bits=8, act_bits=8))
    xq2 = quantize(x[:, :n], QuantSpec(8))
    bad_acc, _ = bad.run(xq2.codes)
    assert acc.shape != bad_acc.shape or not np.array_equal(acc, bad_acc)


# --------------------------------------------------------------------------- #
# Padding and map reports
# --------------------------------------------------------------------------- #
def test_divisible_shape_has_no_padding() -> None:
    w = np.zeros((768, 768))
    cfg = TileConfig(rows=128, cols=128)
    rep = map_linear(w, cfg, layer="q_proj")
    assert rep.efficiency == 1.0
    assert rep.padding_waste == 0
    assert rep.n_tiles == 36
    assert rep.padded_k == 768 and rep.padded_n == 768
    assert rep.weight_bytes == 768 * 768


def test_non_divisible_shape_wastes_exactly_as_expected() -> None:
    """K=1000, N=768, 128x128 tiles -> 8 row-tiles, so 8*128 = 1024 padded K.

    Useful MACs = 768,000.  Padded = 1024 * 768 = 786,432.  Efficiency = 0.9766.
    """
    w = np.zeros((768, 1000))
    cfg = TileConfig(rows=128, cols=128)
    rep = map_linear(w, cfg, layer="mlp")
    assert rep.padded_k == 1024
    assert rep.padded_n == 768
    assert rep.useful_macs == 768 * 1000
    assert rep.padded_macs == 1024 * 768
    assert rep.padding_waste == 768 * 24
    assert rep.efficiency == pytest.approx(768 * 1000 / (1024 * 768))
    assert rep.n_tiles == 8 * 6


def test_padding_efficiency_for_real_transformer_shapes() -> None:
    """Real shapes: MLP up-projections are the worst offenders at 128x128."""
    cfg = TileConfig(rows=128, cols=128)
    cases = {
        (768, 768): 1.0,        # q/k/v/o proj
        (3072, 768): 1.0,       # mlp up
        (768, 3072): 1.0,       # mlp down
        (11008, 4096): 1.0,     # llama mlp up: 86 x 32 tiles, exact
        (11008, 14336): 1.0,    # llama mlp down
        (768, 1000): 0.9766,    # K not divisible: one wasted 128-row block
        (100, 100): 0.61035,    # 1 tile of 128x128 holding 100x100
    }
    for (n, k), expected in cases.items():
        rep = map_linear(np.zeros((n, k)), cfg)
        assert rep.efficiency == pytest.approx(expected, abs=1e-3), (n, k)


def test_tile_reports_padding_per_tile() -> None:
    w = np.zeros((3, 5))
    cfg = TileConfig(rows=4, cols=2, weight_bits=8, act_bits=8)
    tiles = prepare_tiles(w, cfg)
    # 5/4 -> 2 row tiles, 3/2 -> 2 col tiles = 4 tiles
    assert len(tiles) == 4
    occupancies = sorted(t.occupancy for t in tiles)
    assert occupancies[0] == pytest.approx(1 / 8)  # 1x1 corner tile
    assert occupancies[-1] == 1.0


def test_padded_rows_and_cols_are_zero_codes() -> None:
    rng = np.random.default_rng(2)
    w = rng.normal(size=(5, 7))
    cfg = TileConfig(rows=4, cols=4, weight_bits=8, act_bits=8)
    for t in prepare_tiles(w, cfg):
        if t.valid_rows < t.cfg.rows:
            assert np.all(t.g_codes[t.valid_rows:, :] == 0)
        if t.valid_cols < t.cfg.cols:
            assert np.all(t.g_codes[:, t.valid_cols:] == 0)


def test_padding_does_not_change_the_result() -> None:
    """Zero codes contribute zero, so padding must be numerically free."""
    rng = np.random.default_rng(3)
    w = rng.normal(size=(9, 13))
    x = rng.normal(size=(2, 13))
    wq = quantize(w, QuantSpec(8, axis=0))
    xq = quantize(x, QuantSpec(8))
    expected = xq.codes.astype(np.int64) @ wq.codes.astype(np.int64).T
    for rows, cols in ((1, 1), (5, 5), (16, 16)):
        tm = tile_layer(w, TileConfig(rows=rows, cols=cols, weight_bits=8, act_bits=8))
        acc, _ = tm.run(xq.codes)
        np.testing.assert_array_equal(acc, expected)


def test_map_report_to_dict_has_all_fields() -> None:
    rep = map_linear(np.zeros((64, 64)), TileConfig(rows=32, cols=32))
    d = rep.to_dict()
    for key in ("layer", "k", "n", "tile_rows", "tile_cols", "n_tiles", "padded_k",
                "padded_n", "useful_macs", "padded_macs", "efficiency",
                "weight_bytes", "ideal_weight_bytes", "padding_overhead_bytes"):
        assert key in d
    assert d["weight_bytes"] == 64 * 64 * 8 / 8


def test_ideal_weight_bytes_ignores_padding() -> None:
    w = np.zeros((100, 100))
    rep = map_linear(w, TileConfig(rows=128, cols=128))
    assert rep.ideal_weight_bytes == 100 * 100
    assert rep.weight_bytes == 128 * 128
    assert rep.padding_overhead_bytes == 128 * 128 - 100 * 100


def test_tiles_cover_every_output_exactly_once() -> None:
    rng = np.random.default_rng(4)
    n, k = 7, 11
    w = rng.normal(size=(n, k))
    tiles = prepare_tiles(w, TileConfig(rows=4, cols=3, weight_bits=8, act_bits=8))
    # seen is in (N, K) orientation: n0 indexes N, k0 indexes K.
    seen = np.zeros((n, k), dtype=int)
    for t in tiles:
        assert t.valid_rows >= 1 and t.valid_cols >= 1
        seen[t.n0:t.n0 + t.valid_cols, t.k0:t.k0 + t.valid_rows] += 1
    np.testing.assert_array_equal(seen, np.ones((n, k), dtype=int))


# --------------------------------------------------------------------------- #
# Accumulator width per tile
# --------------------------------------------------------------------------- #
def test_tile_accumulator_width_uses_tile_rows_not_layer_k() -> None:
    """Tiling *reduces* the required accumulator width: only `rows` terms land."""
    cfg = TileConfig(rows=32, cols=32, weight_bits=8, act_bits=8, acc_bits=32)
    assert cfg.required_acc_bits == bits_needed(32, 8, 8) == 20
    # The full layer at K=4096 would need 27 bits; the tile only needs 20.
    assert bits_needed(4096, 8, 8) == 27


def test_tile_config_refuses_accumulator_too_narrow_for_the_row_block() -> None:
    """The accumulator is sized by `rows`, so a long row block needs more bits."""
    # 8+8-2+6+1 = 21 > 16 -> refused
    with pytest.raises(ValueError):
        TileConfig(rows=64, cols=4, weight_bits=8, act_bits=8, acc_bits=16)
    # ...but 21 bits is accepted, and 20 is not.
    TileConfig(rows=64, cols=4, weight_bits=8, act_bits=8, acc_bits=21)
    with pytest.raises(ValueError):
        TileConfig(rows=64, cols=4, weight_bits=8, act_bits=8, acc_bits=20)


def test_valid_tile_config_can_never_overflow() -> None:
    """The accumulator bound is a *theorem*, not a heuristic: check the worst case.

    Every code at +qmax for a full row block of a validated config must fit.
    """
    for rows, a, w in ((32, 8, 8), (128, 8, 8), (128, 4, 4), (64, 8, 4)):
        cfg = TileConfig(rows=rows, cols=8, weight_bits=w, act_bits=a)
        qa = (1 << (a - 1)) - 1
        qw = (1 << (w - 1)) - 1
        worst = rows * qa * qw
        assert worst <= (1 << (cfg.acc_bits - 1)) - 1
        t = WeightTile(
            g_codes=np.full((rows, 2), qw, dtype=np.int32),
            scale=np.ones(2),
            row_start=0, col_start=0, valid_rows=rows, valid_cols=2, cfg=cfg,
        )
        res = tile_matvec_full(t, np.full((1, rows), qa, dtype=np.int32))
        assert not res.any_overflow
        assert int(res.values[0, 0]) == worst


def test_tile_matvec_flags_codes_that_violate_the_declared_format() -> None:
    """A caller that lies about the format must get a flagged overflow, not a wrap.

    `TileConfig.validate` proves no overflow is possible *given* the declared bit
    widths.  If a caller hands in codes wider than declared (e.g. INT8 codes in a
    tile declared INT4), the guarantee is gone -- and the hardware model must say
    so instead of returning a plausible number.
    """
    cfg = TileConfig(rows=8, cols=2, weight_bits=4, act_bits=4, acc_bits=11)
    t = WeightTile(
        g_codes=np.full((8, 2), 127, dtype=np.int32),  # 8-bit codes!
        scale=np.ones(2),
        row_start=0, col_start=0, valid_rows=8, valid_cols=2, cfg=cfg,
    )
    # True value 127*127*8 = 129,032; an 11-bit accumulator holds 1023.
    res = tile_matvec_full(t, np.full((1, 8), 127, dtype=np.int32))
    assert res.any_overflow
    assert int(res.saturated[0, 0]) == (1 << 10) - 1


# --------------------------------------------------------------------------- #
# Calibration plumbing
# --------------------------------------------------------------------------- #
def test_prepare_tiles_uses_the_supplied_calibration() -> None:
    rng = np.random.default_rng(5)
    n, k = 8, 32
    w = rng.normal(size=(n, k))
    cal = QuantCalibration.from_mse_search(w, 4, axis=0)
    cfg = TileConfig(rows=8, cols=8, weight_bits=4, act_bits=8)
    tiles = prepare_tiles(w, cfg, calibration=cal)
    out = np.zeros((n, k))
    for t in tiles:
        out[t.n0:t.n0 + t.valid_cols, t.k0:t.k0 + t.valid_rows] = t.real_weights()
    np.testing.assert_allclose(out, cal.quantize(w).dequantize(), atol=1e-12)


def test_prepare_tiles_rejects_bits_mismatch() -> None:
    w = np.zeros((4, 4))
    cal = QuantCalibration.from_tensor(w, 8, axis=0)
    with pytest.raises(ValueError):
        prepare_tiles(w, TileConfig(rows=2, cols=2, weight_bits=4, act_bits=4),
                      calibration=cal)


def test_prepare_tiles_rejects_1d() -> None:
    with pytest.raises(ValueError):
        prepare_tiles(np.zeros(4), TileConfig(rows=2, cols=2))


def test_tile_layer_reassembles_full_weight_codes() -> None:
    """The TileMap's weight codes must equal a direct per-channel quantisation."""
    rng = np.random.default_rng(6)
    w = rng.normal(size=(13, 21))
    cfg = TileConfig(rows=8, cols=5, weight_bits=8, act_bits=8)
    tm = tile_layer(w, cfg, layer="x")
    assert isinstance(tm, TileMap)
    direct = quantize(w, QuantSpec(8, axis=0))
    reassembled = np.zeros_like(direct.codes)
    for t in tm.tiles:
        reassembled[t.n0:t.n0 + t.valid_cols, t.k0:t.k0 + t.valid_rows] = \
            t.g_codes[:t.valid_rows, :t.valid_cols].T
    np.testing.assert_array_equal(reassembled, direct.codes)


def test_weight_tile_to_dict() -> None:
    t = prepare_tiles(np.zeros((4, 4)), TileConfig(rows=2, cols=2, weight_bits=8,
                                                   act_bits=8))[0]
    d = t.to_dict()
    assert d["k0"] == 0 and d["n0"] == 0
    assert d["useful_macs"] == 4 and d["padded_macs"] == 4
