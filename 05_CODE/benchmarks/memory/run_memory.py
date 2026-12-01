"""Weight-store footprint and access-energy benchmark.

This one does not need any other agent's code: it is arithmetic over the
frozen technology table and the model dimensions, which is exactly why it is a
useful independent check on the project's central claim.

It compares, for the same set of layer shapes,
  * bytes of weight storage at 4 and 8 bits,
  * the energy to read those weights once from DRAM (streaming, every token),
  * the energy to read them from on-chip SRAM (resident, no DRAM traffic),
  * the digital MAC energy to consume them,
  * and the analog crossbar cost floor: one DAC per input *per tile pass* and one
    ADC per output, with the crossbar dissipation excluded (it is zero for the
    ideal case) so this is a strict lower bound on the analog path.

The last line is the important one for the energy report: an analog approach
that costs more than this floor cannot win, and one that costs less than it is
mismeasured.
"""

from __future__ import annotations

from typing import Any

from norn.core.energy import (
    DEFAULT_TECH,
    adc_energy,
    dac_energy,
    dram_read_energy,
    mac_energy,
    sram_read_energy,
)

#: Representative LLM linear layers at a small scale.  We keep the parameter
#: count modest so the numbers are easy to check by hand and so the run is
#: instant; the *ratios* are what generalise, and they are scale-free for the
#: streaming case.
LAYERS = {
    "q_proj": (768, 768),
    "k_proj": (768, 768),
    "v_proj": (768, 768),
    "o_proj": (768, 768),
    "ffn_up": (3072, 768),
    "ffn_down": (768, 3072),
    "lm_head": (50257, 768),
}


def _bytes(n_params: int, bits: int) -> int:
    return int((n_params * bits + 7) // 8)


def footprint_and_access_energy(*, seed: int = 20261113, quick: bool = False, **_: Any) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for name, (N, K) in LAYERS.items():
        n_params = N * K
        for bits in (4, 8):
            nbytes = _bytes(n_params, bits)
            # One token of batch-1 decode reads every weight exactly once.
            e_dram_stream = dram_read_energy(n_params * bits)
            e_sram_resident = sram_read_energy(n_params * bits)
            e_macs = n_params * mac_energy(bits)
            # Analog lower bound: K DAC samples + N ADC samples per matvec, no
            # crossbar dissipation, no TIA.  One matvec = one token for this layer.
            e_dac = K * dac_energy(bits)
            e_adc = N * adc_energy(bits)
            rows.append(
                {
                    "layer": name,
                    "N": N,
                    "K": K,
                    "n_params": n_params,
                    "bits": bits,
                    "storage_bytes": nbytes,
                    "storage_mib": nbytes / (1024 * 1024),
                    "dram_stream_j_per_token": e_dram_stream,
                    "sram_resident_j_per_token": e_sram_resident,
                    "digital_mac_j_per_token": e_macs,
                    "analog_dac_j_per_token": e_dac,
                    "analog_adc_j_per_token": e_adc,
                    "analog_periphery_floor_j_per_token": e_dac + e_adc,
                    "dram_over_mac_ratio": e_dram_stream / e_macs if e_macs else float("inf"),
                    "analog_floor_over_digital_j": (e_dac + e_adc) / (e_macs + e_sram_resident)
                    if (e_macs + e_sram_resident)
                    else float("inf"),
                }
            )

    total_params = sum(N * K for N, K in LAYERS.values())
    totals_4 = {
        "params": total_params,
        "dram_stream_j_per_token": sum(
            r["dram_stream_j_per_token"] for r in rows if r["bits"] == 4
        ),
        "sram_resident_j_per_token": sum(
            r["sram_resident_j_per_token"] for r in rows if r["bits"] == 4
        ),
        "digital_mac_j_per_token": sum(r["digital_mac_j_per_token"] for r in rows if r["bits"] == 4),
        "analog_periphery_floor_j_per_token": sum(
            r["analog_periphery_floor_j_per_token"] for r in rows if r["bits"] == 4
        ),
        "storage_bytes": sum(r["storage_bytes"] for r in rows if r["bits"] == 4),
    }

    return {
        "tech_point": DEFAULT_TECH.name,
        "tech_note": DEFAULT_TECH.note,
        "rows": rows,
        "totals_int4": totals_4,
        "interpretation": (
            "analog_periphery_floor is a strict lower bound for the analog path: "
            "DAC + ADC only, zero crossbar/TIA/wire cost.  If a measured analog "
            "energy is below it, the measurement is wrong."
        ),
    }
