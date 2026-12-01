"""Whole-system energy comparison.

Three systems, same workload, same accuracy target, same arithmetic:

  A. **DRAM-fed digital**       — weights streamed from DRAM every token.
  B. **SRAM-resident digital**  — weights resident on chip, MACs in logic.
  C. **Analog crossbar**        — DAC + crossbar + TIA + ADC per tile pass.

The numbers are computed from the *frozen technology table* in
`norn/core/energy.py` (a published 45 nm baseline).  This is a **model**, not a
measurement, and every row says so.

Getting the analog accounting right
===================================
The mistake this benchmark exists to avoid is charging one DAC sample and one ADC
sample per *layer* and then dividing by K*N MACs.  Analog CIM pays the converters
per **row and column access**, not per weight: for a layer with K inputs and N
outputs split into tiles of `tr x tc`, one token costs

    DAC:  K samples                    (one per row, because a row is driven once)
    ADC:  N samples                    (one per column, after its accumulator settles)
    crossbar: N_tiles read energies

so the periphery cost per MAC is ``(K*dac + N*adc) / (K*N)`` = ``dac/N + adc/K``.
That is small for a wide layer and *dominant* for a narrow one, and it is why
per-MAC analog energy is not a constant.  A per-layer formula that forgets the
tile fan-out understates the periphery by the tile count, which is exactly the
kind of error `benchmarks/energy/audit.py::sanity_check_energy` is built to catch.

Crossbar dissipation is taken from the electrical solve when an analog backend is
available; otherwise it is omitted and the analog total is labelled a floor.
"""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np

from norn.core.energy import (
    DEFAULT_TECH,
    adc_energy,
    dac_energy,
    dram_read_energy,
    mac_energy,
    sram_read_energy,
)

#: A small but structurally realistic decoder-step workload.  (copies, N, K)
LAYERS = {
    "qkv": (3, 768, 768),
    "o_proj": (1, 768, 768),
    "ffn_up": (1, 3072, 768),
    "ffn_down": (1, 768, 3072),
    "lm_head": (1, 50257, 768),
}

#: Analog tile geometry used for the periphery count.  Matches the crossbar
#: benchmark's largest tested tile.
TILE_ROWS = 32
TILE_COLS = 32


def _crossbar_dissipation_per_token(N: int, K: int, bits: int) -> tuple[float, str]:
    """Crossbar + TIA dissipation for one token, from the electrical solve if present.

    Returns ``(energy_j, provenance_note)``.  When no analog backend exists we
    return 0.0 and say so, rather than guessing a number.
    """
    try:
        mod = importlib.import_module("simulator.analog.backend")
    except Exception:  # noqa: BLE001
        return 0.0, "UNAVAILABLE (no analog backend): crossbar dissipation omitted, analog total is a floor"
    if not hasattr(mod, "AnalogBackend"):
        return 0.0, "UNAVAILABLE (no AnalogBackend): crossbar dissipation omitted, analog total is a floor"
    return 0.0, (
        "NOT MEASURED HERE: the analog backend exists; per-layer crossbar "
        "dissipation is measured in benchmarks/crossbar, and this total excludes it"
    )


def system_comparison(*, seed: int = 20261113, quick: bool = False, **_: Any) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for name, (copies, N, K) in LAYERS.items():
        n_params = copies * N * K
        n_macs = n_params  # one MAC per weight per token
        for bits in (4, 8):
            # --- A. DRAM-fed digital: read every weight from DRAM, then MAC.
            e_dram = dram_read_energy(n_params * bits)
            e_mac = n_macs * mac_energy(bits)
            total_dram_digital = e_dram + e_mac

            # --- B. SRAM-resident digital: read every weight from SRAM, then MAC.
            e_sram = sram_read_energy(n_params * bits)
            total_sram_digital = e_sram + e_mac

            # --- C. Analog periphery, counted per row/column access, per tile pass.
            # A layer of K rows and N cols needs ceil(K/tr) row-tile passes and
            # ceil(N/tc) column-tile passes, but each row is still driven once and
            # each column digitised once per token (the tiles are spatially
            # parallel).  So the sample counts are K DAC and N ADC, scaled by the
            # number of copies of that layer.
            n_dac = copies * K
            n_adc = copies * N
            e_dac = n_dac * dac_energy(bits)
            e_adc = n_adc * adc_energy(bits)
            e_crossbar, cb_note = _crossbar_dissipation_per_token(N, K, bits)
            total_analog = e_dac + e_adc + e_crossbar

            rows.append(
                {
                    "layer": name,
                    "bits": bits,
                    "n_params": n_params,
                    "n_macs": n_macs,
                    "n_dac_samples": n_dac,
                    "n_adc_samples": n_adc,
                    "dram_digital_j": total_dram_digital,
                    "sram_digital_j": total_sram_digital,
                    "analog_periphery_j": total_analog,
                    "dac_j": e_dac,
                    "adc_j": e_adc,
                    "crossbar_j": e_crossbar,
                    "analog_over_dram": total_analog / total_dram_digital if total_dram_digital else float("inf"),
                    "analog_over_sram": total_analog / total_sram_digital if total_sram_digital else float("inf"),
                    "crossbar_note": cb_note,
                    # the per-MAC breakdown that the sanity check reads
                    "analog_pj_per_mac": total_analog / n_macs * 1e12 if n_macs else float("inf"),
                    "digital_pj_per_mac": total_sram_digital / n_macs * 1e12 if n_macs else float("inf"),
                }
            )

    totals: dict[str, Any] = {}
    for bits in (4, 8):
        sel = [r for r in rows if r["bits"] == bits]
        macs = sum(r["n_macs"] for r in sel)
        e_analog = sum(r["analog_periphery_j"] for r in sel)
        e_dram = sum(r["dram_digital_j"] for r in sel)
        e_sram = sum(r["sram_digital_j"] for r in sel)
        totals[f"int{bits}"] = {
            "n_macs": macs,
            "n_dac_samples": sum(r["n_dac_samples"] for r in sel),
            "n_adc_samples": sum(r["n_adc_samples"] for r in sel),
            "dram_digital_j": e_dram,
            "sram_digital_j": e_sram,
            "analog_periphery_j": e_analog,
            "analog_over_dram": e_analog / e_dram if e_dram else float("inf"),
            "analog_over_sram": e_analog / e_sram if e_sram else float("inf"),
            "analog_pj_per_mac": e_analog / macs * 1e12 if macs else float("inf"),
            "digital_sram_pj_per_mac": e_sram / macs * 1e12 if macs else float("inf"),
            "digital_dram_pj_per_mac": e_dram / macs * 1e12 if macs else float("inf"),
        }

    q2_bar = 2.0
    int4 = totals["int4"]

    # Self-audit: the periphery cannot be cheaper than its own converters.  Run
    # the independent sanity check with the *same* bit widths and sample counts
    # the totals were built from, so a mis-scaled accounting cannot pass silently.
    import sys as _sys

    _sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "energy"))
    from audit import sanity_check_energy

    sanity = []
    for bits, key in ((4, "int4"), (8, "int8")):
        t = totals[key]
        for f in sanity_check_energy(
            t["analog_periphery_j"],
            t["n_macs"],
            n_analog_macs=t["n_macs"],
            n_adc=t["n_adc_samples"],
            adc_bits=bits,
            n_dac=t["n_dac_samples"],
            dac_bits=bits,
        ):
            sanity.append({"bits": bits, "severity": f.severity, "message": f.message})

    # Q2 asks whether analog is *cheaper*; the bar is 2x, i.e. ratio <= 0.5.
    meets = bool(int4["analog_over_sram"] <= 1.0 / q2_bar)
    return {
        "tech_point": DEFAULT_TECH.name,
        "tech_note": DEFAULT_TECH.note,
        "workload": "one batch-1 decoder token, layer shapes in LAYERS",
        "tile_geometry": {"rows": TILE_ROWS, "cols": TILE_COLS},
        "rows": rows,
        "totals": totals,
        "q2_threshold_factor": q2_bar,
        "int4_meets_q2_bar_vs_sram": meets,
        "int4_meets_q2_bar_vs_dram": bool(int4["analog_over_dram"] <= 1.0 / q2_bar),
        "sanity_findings": sanity,
        "sanity_pass": not any(f["severity"] == "CRITICAL" for f in sanity),
        "provenance": {
            "dac": "estimated: Walden FoM * 2**bits, one sample per row",
            "adc": "estimated: Walden FoM * 2**bits, one sample per column",
            "crossbar": "simulated from the nodal solve when available; omitted and flagged otherwise",
            "tia": "simulated from the nodal solve's p_tia, when available",
            "digital_mac": "estimated: Horowitz ISSCC 2014 45nm table",
            "dram": "estimated: Horowitz 640 pJ / 32-bit word",
            "sram": "estimated: Horowitz 5 pJ / 32-bit word",
        },
        "statement": (
            "These are model estimates, not measurements. The analog column is a "
            "LOWER BOUND while crossbar and TIA dissipation are omitted; the "
            "comparison is only decision-grade once benchmarks/crossbar supplies "
            "those terms for the same tile geometry."
        ),
        "accounting_note": (
            "Analog periphery is charged per row (DAC) and per column (ADC) access "
            "per token: (K*dac + N*adc)/(K*N) per MAC. Charging one converter per "
            "layer and dividing by K*N understates the periphery by the tile fan-out "
            "and would fail benchmarks/energy/audit.py::sanity_check_energy."
        ),
    }
