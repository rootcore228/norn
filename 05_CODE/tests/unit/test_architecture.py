"""Unit tests for `norn.core.architecture` (A1, system architecture).

These test the *cost model*, not physics.  Every energy assertion is about
monotonicity or an exact algebraic identity, so the tests stay valid when the
underlying energy table changes.
"""

from __future__ import annotations

import math

import pytest

from norn.core.architecture import (
    DEFAULT_SYSTEM,
    MODEL_PRESETS,
    SMALL_SYSTEM,
    ChipConfig,
    ModelPreset,
    SystemConfig,
    TileGeometry,
    estimate_kv_cache_bytes,
    estimate_weight_bytes,
)

# --------------------------------------------------------------------------- #
# Model presets
# --------------------------------------------------------------------------- #
def test_preset_param_counts_match_their_stated_scale():
    """Each preset's derived parameter count must land within 15% of its name.

    This is the guard the brief imposes: if a shape does not produce the scale in
    its name, the shape is wrong, not the claim.  The deviations we had to make
    are recorded in `norn.core.architecture.DEVIATIONS`.
    """
    for name, preset in MODEL_PRESETS.items():
        err = abs(preset.params_error_vs_target)
        assert err <= 0.15, (
            f"{name}: derived {preset.total_params_b:.4f}B vs target "
            f"{preset.target_params_b:.4f}B ({err:+.1%} > 15%)"
        )


def test_presets_are_ordered_and_named_consistently():
    sizes = [MODEL_PRESETS[k].total_params for k in
             ("tiny-20m", "gpt2-125m", "llama-1.3b", "llama-7b")]
    assert sizes == sorted(sizes), "presets must be strictly increasing in size"
    assert len(set(sizes)) == len(sizes)


def test_layer_shapes_are_in_pytorch_orientation_and_sum_to_total():
    """Per-layer shapes must account for every parameter exactly."""
    for preset in MODEL_PRESETS.values():
        shapes = preset.layer_shapes()
        assert set(shapes) == {
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj", "lm_head",
        }
        per_layer = sum(n * k for (n, k) in
                        (shapes[key] for key in shapes if key != "lm_head"))
        assert per_layer == preset.params_per_layer
        head = 0 if preset.tie_embeddings else shapes["lm_head"][0] * shapes["lm_head"][1]
        assert preset.total_params == preset.layers * per_layer + preset.embedding_params + head


def test_gqa_shrinks_kv_projection_but_not_q():
    p = MODEL_PRESETS["llama-7b"]
    shapes = p.layer_shapes()
    q_out, q_in = shapes["q_proj"]
    k_out, k_in = shapes["k_proj"]
    assert q_out == p.n_heads * p.head_dim
    assert k_out == p.n_kv_heads * p.head_dim
    assert q_in == k_in == p.d_model
    assert q_out == 4 * k_out, "7B preset is GQA-4 grouped, i.e. 32/8"


def test_attention_plus_ffn_plus_embeddings_is_the_whole_model():
    for p in MODEL_PRESETS.values():
        assert p.attn_params + p.ffn_params == p.params_per_layer
        assert p.total_params >= p.layers * p.params_per_layer


# --------------------------------------------------------------------------- #
# Byte estimators
# --------------------------------------------------------------------------- #
def test_weight_bytes_scales_with_precision():
    """Doubling the bit width doubles the payload, up to byte rounding."""
    n = 1_000_003
    b4, b8 = estimate_weight_bytes(n, 4), estimate_weight_bytes(n, 8)
    assert b4 == math.ceil(n * 4 / 8)
    assert b8 == math.ceil(n * 8 / 8)
    # 4-bit packs two weights per byte, so b8 is within one byte of 2*b4.
    assert abs(b8 - 2 * b4) <= 1
    assert estimate_weight_bytes(0, 4) == 0


def test_weight_bytes_rejects_bad_input():
    with pytest.raises(ValueError):
        estimate_weight_bytes(-1, 4)
    with pytest.raises(ValueError):
        estimate_weight_bytes(10, 0)
    with pytest.raises(ValueError):
        estimate_weight_bytes(10, 64)


def test_kv_cache_formula_matches_hand_computation():
    p = MODEL_PRESETS["llama-7b"]
    seq, batch, bits = 1024, 1, 4
    expected = 2 * p.layers * p.kv_dim * seq * batch * bits // 8
    assert estimate_kv_cache_bytes(p, seq, batch, bits) == expected
    # 32 layers * 8 kv heads * 128 = 32768 kv_dim; 2*32*32768*1024*4/8 = 33.55 MB
    assert expected == 33 << 20 or abs(expected - 33_554_432) <= 1


def test_kv_cache_grows_linearly_and_rejects_negative():
    p = MODEL_PRESETS["llama-1.3b"]
    a = estimate_kv_cache_bytes(p, 128, 1)
    b = estimate_kv_cache_bytes(p, 256, 1)
    c = estimate_kv_cache_bytes(p, 256, 2)
    assert b == 2 * a
    assert c == 2 * b
    with pytest.raises(ValueError):
        estimate_kv_cache_bytes(p, -1, 1)


def test_kv_cache_accepts_a_plain_dict():
    as_dict = {"layers": 4, "n_heads": 8, "d_model": 256}
    as_preset_like = estimate_kv_cache_bytes(as_dict, 8, 1, 4)
    assert as_preset_like == 2 * 4 * 256 * 8 * 4 // 8


# --------------------------------------------------------------------------- #
# Tile geometry validation
# --------------------------------------------------------------------------- #
def test_validate_rejects_incoherent_tiles():
    good = dict(rows=64, cols=64, adc_bits=6, dac_bits=4)
    TileGeometry(**good)  # must not raise

    with pytest.raises(ValueError):
        TileGeometry(rows=0, cols=64)
    with pytest.raises(ValueError):
        TileGeometry(rows=64, cols=-8)
    with pytest.raises(ValueError):
        TileGeometry(**{**good, "adc_bits": 0})
    with pytest.raises(ValueError):
        TileGeometry(**{**good, "dac_bits": 0})
    with pytest.raises(ValueError):
        TileGeometry(**{**good, "r_wire_col_ohm": -1.0})
    with pytest.raises(ValueError):
        TileGeometry(**{**good, "r_wire_row_ohm": -1e-3})
    with pytest.raises(ValueError):
        TileGeometry(**{**good, "c_device_f": 0.0})
    with pytest.raises(ValueError):
        TileGeometry(**{**good, "g_min_s": 1e-3, "g_max_s": 1e-3})
    with pytest.raises(ValueError):
        TileGeometry(**{**good, "g_min_s": -1e-6})
    with pytest.raises(ValueError):
        TileGeometry(**{**good, "v_read_v": 0.0})
    with pytest.raises(ValueError):
        TileGeometry(**{**good, "clock_hz": 0.0})
    with pytest.raises(ValueError):
        TileGeometry(**{**good, "peripheral_overhead": 0.5})


def test_validate_rejects_bad_chip_and_system():
    tile = TileGeometry(rows=8, cols=8)
    with pytest.raises(ValueError):
        ChipConfig("bad", tile, tiles_rows=0, tiles_cols=4)
    with pytest.raises(ValueError):
        ChipConfig("bad", tile, tiles_rows=4, tiles_cols=4, sram_bytes=0)
    good_chip = ChipConfig("ok", tile, tiles_rows=2, tiles_cols=2)
    with pytest.raises(ValueError):
        SystemConfig("empty", chips=())
    with pytest.raises(ValueError):
        SystemConfig("weird", chips=(good_chip,), topology="smoke-signal")


# --------------------------------------------------------------------------- #
# Geometry identities
# --------------------------------------------------------------------------- #
def test_differential_tiles_cost_exactly_two_times_the_devices():
    for rows, cols in ((16, 16), (64, 128), (512, 512)):
        diff = TileGeometry(rows=rows, cols=cols, signed=True)
        single = TileGeometry(rows=rows, cols=cols, signed=False)
        assert diff.devices == single.devices == rows * cols
        assert diff.physical_devices == 2 * single.physical_devices
        assert diff.physical_devices == 2 * rows * cols
        assert diff.is_differential is True and single.is_differential is False
        # Area, and therefore the periphery that is sized to it, doubles too.
        assert diff.cell_area_mm2 == pytest.approx(2 * single.cell_area_mm2)


def test_area_uses_f_squared_and_overhead():
    t = TileGeometry(rows=32, cols=32, feature_size_m=20e-9,
                     cell_area_factor_f2=12.0, peripheral_overhead=6.0)
    cell_mm2 = t.physical_devices * 12.0 * (20e-9) ** 2 * 1e6
    assert t.cell_area_mm2 == pytest.approx(cell_mm2)
    assert t.area_mm2 == pytest.approx(6.0 * cell_mm2)


def test_adc_and_dac_counts_follow_the_column_and_row_axes():
    t = TileGeometry(rows=48, cols=96)
    assert t.adc_samples_per_matvec == 96
    assert t.dac_updates_per_matvec == 48
    assert t.energy_per_matvec_j() > 0


# --------------------------------------------------------------------------- #
# Energy monotonicity
# --------------------------------------------------------------------------- #
def test_energy_increases_with_adc_resolution():
    """Walden FoM is P/(2^ENOB * fs), so energy per sample doubles per bit."""
    t = TileGeometry(rows=64, cols=64, adc_bits=4)
    energies = [t.energy_per_matvec_j(adc_bits=b) for b in range(2, 13)]
    assert all(b > a for a, b in zip(energies, energies[1:])), energies
    # Strictly superlinear: the ADC term doubles per bit until the RC term is
    # swamped, so the 12-bit point must exceed 2x the 11-bit point minus the RC
    # floor.  Check the ratio of the ADC component itself instead.
    from norn.core.energy import adc_energy
    assert adc_energy(9) == pytest.approx(2 * adc_energy(8))


def test_energy_increases_with_dac_resolution():
    t = TileGeometry(rows=64, cols=64, dac_bits=4)
    energies = [t.energy_per_matvec_j(dac_bits=b) for b in range(2, 13)]
    assert all(b > a for a, b in zip(energies, energies[1:])), energies


def test_energy_is_monotonic_in_both_resolutions_jointly():
    t = TileGeometry(rows=32, cols=32)
    grid = {(a, d): t.energy_per_matvec_j(adc_bits=a, dac_bits=d)
            for a in (4, 6, 8) for d in (4, 6, 8)}
    for (a1, d1), e1 in grid.items():
        for (a2, d2), e2 in grid.items():
            if a2 >= a1 and d2 >= d1 and (a2, d2) != (a1, d1):
                assert e2 > e1, f"E({a2},{d2})={e2} !> E({a1},{d1})={e1}"


def test_energy_per_matvec_equals_the_sum_of_its_parts():
    t = TileGeometry(rows=40, cols=24, adc_bits=6, dac_bits=4)
    parts = t.energy_breakdown_j()
    assert set(parts) == {"dac", "adc", "crossbar", "tia"}
    assert t.energy_per_matvec_j() == pytest.approx(sum(parts.values()))
    assert all(v > 0 for v in parts.values())


def test_adc_dominates_at_the_default_operating_point():
    """The headline finding the energy module predicts: ADC owns the energy."""
    t = TileGeometry(rows=128, cols=128, adc_bits=6, dac_bits=4)
    parts = t.energy_breakdown_j()
    assert parts["adc"] == max(parts.values())
    assert parts["adc"] / sum(parts.values()) > 0.5


# --------------------------------------------------------------------------- #
# The tile-size tradeoff
# --------------------------------------------------------------------------- #
def test_tile_size_tradeoff():
    """Larger tiles cut peripheral energy per MAC and cost RC settling time.

    Fixed ``cols`` (the ADC count) and fixed total MAC count per MATVEC; grow
    ``rows``.  Then:

    * ADC energy scales with ``cols`` while MACs scale with ``rows*cols``, so the
      ADC component *per MAC* falls exactly like ``1/rows``.
    * DAC energy per MAC is constant at fixed ``cols`` (``1/cols``).
    * Crossbar and TIA energy per MAC rise once the read window is RC-limited,
      because the window grows like ``2.2*R*C`` with ``R`` and ``C`` both linear
      in ``rows``.
    * Read latency rises quadratically in ``rows``.

    So total analog energy per MAC has an **interior minimum**.  That minimum is
    the tile-size crossing point and this test computes it rather than asserting
    a magic tile size.
    """
    cols = 128
    rows_list = [16, 32, 64, 128, 256, 512, 1024, 2048]
    tiles = [TileGeometry(rows=r, cols=cols, adc_bits=6, dac_bits=4) for r in rows_list]

    adc_e = __import__("norn.core.energy", fromlist=["adc_energy"]).adc_energy(6)

    # 1. ADC peripheral energy per MAC falls exactly like 1/rows at fixed cols.
    adc_per_mac = [t.energy_breakdown_j()["adc"] / t.devices for t in tiles]
    for t, e in zip(tiles, adc_per_mac):
        assert e == pytest.approx(adc_e / t.rows)
    # Combined ADC+DAC (all the per-column / per-row periphery) also falls.
    peri_per_mac = [
        (t.energy_breakdown_j()["adc"] + t.energy_breakdown_j()["dac"]) / t.devices
        for t in tiles
    ]
    for a, b in zip(peri_per_mac, peri_per_mac[1:]):
        assert b < a, f"peripheral energy per MAC must fall with rows: {peri_per_mac}"

    # 2. Read latency strictly increases; the RC part scales exactly with rows^2.
    lat = [t.read_latency_s() for t in tiles]
    for a, b in zip(lat, lat[1:]):
        assert b > a, f"read latency must grow with tile height: {lat}"
    rc = [t.rc_settling_s for t in tiles]
    for i in range(1, len(rc)):
        assert rc[i] == pytest.approx(4 * rc[i - 1], rel=1e-12)  # row count doubles

    # 3. Once the read window is RC-limited (not ADC-conversion-limited), the
    #    wire+TIA energy per MAC rises.  Below that point it is flat-ish and
    #    falls, because every MATVEC pays the same fixed ADC conversion time.
    rc_limited = [t for t in tiles if t.rc_settling_s > t.adc_conversion_s()]
    assert len(rc_limited) >= 3, "test needs tiles in the RC-limited regime"
    wire_per_mac = [
        (t.energy_breakdown_j()["crossbar"] + t.energy_breakdown_j()["tia"]) / t.devices
        for t in rc_limited
    ]
    for a, b in zip(wire_per_mac, wire_per_mac[1:]):
        assert b > a, f"wire/TIA energy per MAC must rise once RC-limited: {wire_per_mac}"

    # 4. Total analog energy per MAC has an interior minimum: the crossing point.
    total_per_mac = [t.energy_per_mac_j() for t in tiles]
    i_min = min(range(len(tiles)), key=lambda i: total_per_mac[i])
    assert 0 < i_min < len(tiles) - 1, (
        "the minimum must be interior, otherwise there is no tile-size tradeoff: "
        f"{list(zip(rows_list, total_per_mac))}"
    )
    # Analytic crossing.  Per MAC, at fixed cols:
    #   adc_e/rows                                 (ADC, falls as 1/rows)
    #   + V^2*(gmin+gmax)*(2.2*R_col*C_dev*rows^2 + 1/fs)   (conduction, grows as rows^2)
    #   + P_tia*2.2*R_col*C_dev*rows                        (TIA, grows as rows)
    # Minimising gives  2*k*r^3 + m*r^2 - adc_e = 0  where
    #   k = V^2 (gmin+gmax) * 2.2 * r_col * c_dev
    #   m = P_tia * 2.2 * r_col * c_dev
    t0 = tiles[0]
    k = t0.v_read_v**2 * (t0.g_min_s + t0.g_max_s) * 2.2 * t0.r_wire_col_ohm * t0.c_device_f
    m = t0.tia_power_w * 2.2 * t0.r_wire_col_ohm * t0.c_device_f
    lo, hi = 1.0, 1e6
    f = lambda r: 2 * k * r**3 + m * r**2 - adc_e
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
    rows_cross = 0.5 * (lo + hi)
    # The discrete grid minimum must sit within one octave of the analytic one.
    assert 0.5 <= rows_list[i_min] / rows_cross <= 2.0, (
        f"analytic crossing rows={rows_cross:.0f}, discrete minimum at rows={rows_list[i_min]}"
    )
    assert 100 < rows_cross < 10_000, f"crossing point {rows_cross:.0f} rows is implausible"


def test_small_tile_has_lower_latency_than_large_tile():
    """The other half of the tradeoff, stated directly."""
    small = TileGeometry(rows=64, cols=512)
    large = TileGeometry(rows=512, cols=512)
    assert small.read_latency_s() < large.read_latency_s()
    assert small.energy_per_mac_j() > large.energy_per_mac_j()


def test_rc_settling_matches_the_stated_formula():
    t = TileGeometry(rows=100, cols=10, r_wire_col_ohm=10.0, c_device_f=1e-15)
    assert t.r_col_total_ohm == pytest.approx(1000.0)
    assert t.c_col_total_f == pytest.approx(100e-15)
    assert t.rc_settling_s == pytest.approx(2.2 * 1000.0 * 100e-15)
    assert t.read_latency_s() > t.rc_settling_s


# --------------------------------------------------------------------------- #
# Endorsed configurations
# --------------------------------------------------------------------------- #
def test_small_system_validates_and_is_laptop_sized():
    SMALL_SYSTEM.validate()
    d = SMALL_SYSTEM.describe()
    assert d["n_chips"] == 1
    assert d["total_devices"] < 2_000_000, "small system must not blow up this laptop"
    assert SMALL_SYSTEM.total_sram_bytes <= 8 * 1024 * 1024


def test_default_system_validates_and_fits_the_1_3b_model():
    DEFAULT_SYSTEM.validate()
    needs = estimate_weight_bytes(MODEL_PRESETS["llama-1.3b"].total_params, 4)
    assert DEFAULT_SYSTEM.weight_capacity_bytes >= needs, (
        f"reference system holds {DEFAULT_SYSTEM.weight_capacity_bytes/1e6:.0f} MB "
        f"but the 1.3B model needs {needs/1e6:.0f} MB"
    )
    assert DEFAULT_SYSTEM.n_chips >= 2, "the reference product is multi-chip"
    assert DEFAULT_SYSTEM.topology in {"mesh", "torus"}


def test_system_describe_is_json_serialisable():
    import json
    for syscfg in (SMALL_SYSTEM, DEFAULT_SYSTEM):
        blob = json.dumps(syscfg.describe())
        assert "total_devices" in blob


def test_capacity_scales_roughly_linearly_in_chips():
    one = DEFAULT_SYSTEM.chips[0]
    assert DEFAULT_SYSTEM.total_devices == DEFAULT_SYSTEM.n_chips * one.total_devices
    assert DEFAULT_SYSTEM.total_area_mm2 == pytest.approx(
        DEFAULT_SYSTEM.n_chips * one.total_area_mm2
    )


def test_adc_bank_is_the_area_wall_and_we_say_so():
    """Documented honestly: converters, not cells, own the reference die."""
    one = DEFAULT_SYSTEM.chips[0]
    assert one.adc_area_mm2 > one.array_area_mm2, (
        "if this ever flips, docs/limitations.md L3 must be rewritten"
    )
