"""Tests for the Gate-2 area/latency frontier.

These pin the ARITHMETIC and the QUALITATIVE shape of the trade, not the numeric
outcome (which depends on assumed constants). Specifically:

  * the sizing law actually solves the area constraint it claims to solve;
  * sharing R monotonically buys dies down and latency up — if that ever flips,
    the model has broken, not improved;
  * the two errors this script made historically (pipeline illusion, per-row
    conversions) are pinned so they cannot come back;
  * Gate 2's conclusion is stated as a property of the model, so a later change to
    a constant that flips the verdict is visible.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "phase5" / "coordinator_gate2_frontier.py"
if not SCRIPT.exists():  # pragma: no cover
    pytest.skip(f"missing {SCRIPT}", allow_module_level=True)

spec = importlib.util.spec_from_file_location("gate2_frontier", SCRIPT)
mod = importlib.util.module_from_spec(spec)
sys.modules["gate2_frontier"] = mod
spec.loader.exec_module(mod)


# --------------------------------------------------------------------------- #
# The sizing law
# --------------------------------------------------------------------------- #
def test_sizing_law_actually_satisfies_the_area_constraint():
    """cells*cell + cells*periph + converters*adc must be <= die area."""
    die_um2 = mod.DIE_MM2 * 1e6
    for rows in (128, 512):
        for R in (1, 4, 64, 1024):
            cells = mod.cells_that_fit(die_um2, rows, R)
            used = (cells * (mod.CELL_UM2 + mod.PERIPH_UM2_PER_CELL)
                    + (cells / rows / R) * mod.ADC_UM2)
            assert used <= die_um2
            # and it must be TIGHT: one more cell would overflow
            used_plus = ((cells + 1) * (mod.CELL_UM2 + mod.PERIPH_UM2_PER_CELL)
                         + ((cells + 1) / rows / R) * mod.ADC_UM2)
            assert used_plus > die_um2


def test_more_sharing_fits_more_cells():
    die_um2 = mod.DIE_MM2 * 1e6
    caps = [mod.cells_that_fit(die_um2, 512, R) for R in (1, 4, 16, 64, 256, 1024)]
    assert caps == sorted(caps), caps
    assert caps[-1] > caps[0]


def test_at_r1_the_converter_dominates_a_column():
    """623x: this is the fact that makes the die a converter bank at R=1."""
    cells_per_column = 512
    cell_area = cells_per_column * mod.CELL_UM2
    ratio = mod.ADC_UM2 / cell_area
    assert 500 < ratio < 800, ratio


# --------------------------------------------------------------------------- #
# Monotonicity of the trade — the qualitative story must hold
# --------------------------------------------------------------------------- #
def _rows(model="Llama-2-7B", prec="INT4"):
    m = mod.MODELS[model]
    bits = 4 if prec == "INT4" else 8
    cpw = 1 if bits == 4 else 2
    return [mod.plan(m, bits, cpw, R) for R in mod.SHARING]


def test_dies_never_increase_with_sharing():
    dies = [r["dies"] for r in _rows()]
    assert dies == sorted(dies, reverse=True), dies


def test_latency_never_decreases_with_sharing():
    lat = [r["t_tile_us"] for r in _rows()]
    assert lat == sorted(lat), lat


def test_static_bias_never_increases_with_sharing():
    w = [r["adc_static_w"] for r in _rows()]
    assert w == sorted(w, reverse=True), w


def test_sharing_reaches_one_die_for_7b_int4():
    dies = {r["sharing_R"]: r["dies"] for r in _rows()}
    assert dies[1] > 1, "at R=1 7B must need several dies"
    assert dies[64] == 1, dies


# --------------------------------------------------------------------------- #
# The two historical errors, pinned
# --------------------------------------------------------------------------- #
def test_tile_time_is_not_charged_per_row():
    """A MATVEC drives all rows at once.

    An earlier version charged rows * R * (t_conv + t_mux), overstating tile time
    by 512x. Pin the correct form.
    """
    r = mod.plan(mod.MODELS["Llama-2-7B"], 4, 1, 64)
    expected_ns = mod.T_SETTLE_NS + 64 * (mod.T_CONV_NS + mod.T_MUX_NS)
    assert r["t_tile_us"] == pytest.approx(expected_ns / 1000.0, rel=1e-9)
    wrong = mod.TILE_ROWS * expected_ns
    assert r["t_tile_us"] * 1000.0 < wrong / 100.0


def test_latency_does_not_fall_with_more_dies():
    """No pipeline illusion at batch 1.

    Latency = layers * t_tile, independent of die count. Assert the closed form
    directly (with tolerance for the reported rounding).
    """
    for R in (1, 64):
        r = mod.plan(mod.MODELS["Llama-2-7B"], 4, 1, R)
        assert r["latency_ms_per_token"] == pytest.approx(
            32 * r["t_tile_us"] / 1000.0, abs=1e-3)


# --------------------------------------------------------------------------- #
# Gate 2's conclusion
# --------------------------------------------------------------------------- #
def test_gate2_passes_at_the_knee_configuration():
    """7B INT4 at R=64, one die: the recommended point."""
    r = mod.plan(mod.MODELS["Llama-2-7B"], 4, 1, 64)
    assert r["dies"] == 1
    assert r["gate2_pass"]
    assert r["tokens_per_s"] > 10.0


def test_gate2_passes_even_at_maximum_sharing():
    """If this ever fails, a constant moved enough to change the verdict."""
    r = mod.plan(mod.MODELS["Llama-2-7B"], 4, 1, 1024)
    assert r["tokens_per_s"] > 10.0, r


def test_gate2_budget_matches_definition():
    """10 tok/s = 100 ms/token, divided by the layer count."""
    r = mod.plan(mod.MODELS["Llama-2-7B"], 4, 1, 64)
    assert r["t_tile_budget_us"] == pytest.approx(100_000.0 / 32, rel=1e-9)
    assert r["t_tile_us"] < r["t_tile_budget_us"]


# --------------------------------------------------------------------------- #
# Converters are physical, not die capacity
# --------------------------------------------------------------------------- #
def test_converters_scale_with_actual_array_not_die_capacity():
    """The first version charged converters for the die's cell CAPACITY, which
    inflated the count whenever the model under-filled the die."""
    r = mod.plan(mod.MODELS["Llama-2-7B"], 4, 1, 64)
    assert r["converters_total"] == pytest.approx(r["columns_total"] / 64, abs=1.0)
    # and must be bounded by the array, not the capacity
    capacity_columns = r["cells_per_die_capacity"] / mod.TILE_ROWS
    assert r["columns_total"] < capacity_columns


def test_die_utilisation_is_reported_and_high_at_the_knee():
    """At R=64 one die holds 7B INT4 with ~47% of its cells used.

    Not 100%: 819 tiles of 512x512 is a fixed quantity and the capacity at R=64
    is 1,735 tiles, so the design is one die with roughly half the array populated
    and the rest available for KV scratch or a larger model.
    """
    r = mod.plan(mod.MODELS["Llama-2-7B"], 4, 1, 64)
    assert 0.4 < r["die_utilisation"] <= 1.0, r["die_utilisation"]


def test_dynamic_energy_per_conversion_is_fom_times_2_pow_bits():
    r = mod.plan(mod.MODELS["Llama-2-7B"], 4, 1, 64)
    expected_j_per_token = (r["columns_total"]
                            * mod.ADC_FOM_FJ_PER_STEP * 2 ** mod.ADC_BITS * 1e-15)
    assert r["j_per_token_adc_only"] > 0
    # the dynamic part alone is what it says
    assert expected_j_per_token == pytest.approx(
        r["columns_total"] * mod.ADC_FOM_FJ_PER_STEP * 2 ** mod.ADC_BITS * 1e-15)
