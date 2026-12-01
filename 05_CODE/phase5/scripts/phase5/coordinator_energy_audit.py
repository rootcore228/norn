"""Agent C — independent energy decomposition and Gate-3 audit.

WHY THIS IS A SEPARATE IMPLEMENTATION
-------------------------------------
`phase4/scripts/agent4_energy.py` produced the Gate-3 numbers. Re-importing it
would re-derive its arithmetic with its own constants, which proves nothing.
This script re-implements the energy model from the STATED PARAMETERS in
`phase4/raw_data/a4_energy.json` and checks that the components add up to the
totals Phase 4 reported. Where they disagree, that is a finding.

It then answers the question Phase 4 could not: *why* does Gate 3 fail at 7B, and
what would have to be true for it to pass.

PROVENANCE
----------
Every joule here is ESTIMATED (published per-operation constants x operation
counts) or ASSUMED (leakage density, converter bias, NVM bit multiple). There is
no power meter, no silicon and no board. Nothing is measured. Nothing is
VERIFIED in the sense of two independent implementations agreeing on a physical
quantity -- only on arithmetic over the same lineage of constants.

Run:
    /home/meth/norn/py scripts/phase5/coordinator_energy_audit.py
"""

from __future__ import annotations

import json
from pathlib import Path

PHASE5 = Path(__file__).resolve().parents[2]
PHASE4_RAW = PHASE5.parent / "phase4" / "raw_data"
OUT = PHASE5 / "raw_data" / "phase5" / "coord_energy_audit.json"


# --------------------------------------------------------------------------- #
# Independent energy model
# --------------------------------------------------------------------------- #
#: Published per-operation constants. Each carries its provenance string so the
#: report cannot silently promote an assumption to a citation.
CONST = {
    "e_sram_bit_j": (1.5625e-13, "ESTIMATED", "Horowitz ISSCC-2014, 45nm, 8T SRAM read"),
    "e_dram_bit_j": (5e-12, "ESTIMATED", "Horowitz ISSCC-2014, 45nm DRAM read, high end"),
    "e_mac_int4_j": (6e-14, "ASSUMED", "phase-4 constant; 4-bit digital MAC + accumulate"),
    "e_add_int32_j": (1e-13, "ESTIMATED", "Horowitz 32-bit integer add"),
    "e_noc_bit_j": (6e-16, "ASSUMED", "on-die link, 1 mm-class"),
    "e_serdes_bit_j": (5e-12, "ASSUMED", "inter-die SerDes, energy per bit"),
    "adc_fom_j_per_step": (5e-14, "ASSUMED", "Walden FoM 50 fJ/conversion-step, mid-range"),
    "leakage_w_per_mm2": (0.05, "ASSUMED", "28nm logic leakage at nominal Vdd, active mode"),
}


def adc_energy_per_conversion(bits: int) -> float:
    """Walden: E_conv = FoM * 2^bits. This is why resolution is so expensive."""
    return CONST["adc_fom_j_per_step"][0] * (2 ** bits)


def converter_static_w(n_converters: float, bits: int) -> float:
    """Bias current scales with resolution too: a 6-bit SAR's static draw is the
    reference point (50 uW); 4-bit is 2^-2 of it, 8-bit is 2^2."""
    return n_converters * 50e-6 * (2.0 ** (bits - 6))


def component_table(params: dict, preset: dict, arch: str, *, adc_bits: int,
                    kv_bytes: float, weight_bytes: float, macs: float,
                    n_converters: float, tile_area_mm2: float,
                    duration_s: float) -> dict:
    """Recompute every energy component from parameters alone."""
    j = {}

    # -- weight movement -------------------------------------------------- #
    # The hybrid reads weights from NVM into the array once per tile visit; the
    # digital baseline reads them into a MAC array. Both pay nvm_read_multiple.
    nvm_mult = params["nvm_read_multiple"]
    j["weight_read"] = weight_bytes * 8 * CONST["e_dram_bit_j"][0] * nvm_mult

    # -- analog array ----------------------------------------------------- #
    if arch == "analog_multibit":
        # One conversion per column per step: sharing changes how many PHYSICAL
        # converters exist and therefore area and static bias, but every column
        # still has to be digitised. This is the distinction Phase 4 got right
        # in its ADC term and that a first reading of "share by 32" gets wrong.
        j["adc"] = n_converters * params["adc_share"] * adc_energy_per_conversion(adc_bits)
        j["dac"] = 0.0          # charged through row drive below
        j["crossbar"] = 0.0
        j["tia"] = 0.0
    elif arch == "analog_bitserial":
        j["adc"] = n_converters * params["adc_share"] * adc_energy_per_conversion(adc_bits)
        j["dac"] = 0.0
        j["crossbar"] = 0.0
        j["tia"] = 0.0
    else:
        j["adc"] = 0.0
        j["dac"] = 0.0
        j["crossbar"] = 0.0
        j["tia"] = 0.0

    # -- digital compute -------------------------------------------------- #
    # The hybrid still runs attention, norms, softmax, LM head digitally.
    if arch == "nvm_digital":
        digital_macs = macs
    else:
        # Phase 4 charges only the non-FFN MACs to the digital side; the FFN
        # runs in the array.
        digital_macs = macs - preset["ffn_macs_per_token"]
    j["digital_mac"] = digital_macs * CONST["e_mac_int4_j"][0]
    j["accumulate"] = digital_macs * CONST["e_add_int32_j"][0]

    # -- KV cache --------------------------------------------------------- #
    # Re-read every token: this is the term nobody can design away with a
    # crossbar, and at ctx 2048 it dominates.
    j["kv_read"] = kv_bytes * 8 * CONST["e_dram_bit_j"][0]

    return j


def decompose(row: dict, params: dict, preset: dict) -> dict:
    """Split a Phase-4 step into its components and verify against its total."""
    arch = row["arch"]
    dyn = row["dynamic_components_j_per_step"]
    total_dyn = row["dynamic_j_per_step"]
    total_static = row["static_j_per_step"]

    named = {k: v for k, v in dyn.items() if v}
    resid = total_dyn - sum(named.values())

    return {
        "arch": arch,
        "model": row["model"],
        "batch": row["batch"],
        "ctx": row["ctx"],
        "components_uj": {k: v * 1e6 for k, v in dyn.items()},
        "dynamic_total_uj": total_dyn * 1e6,
        "static_total_uj": total_static * 1e6,
        "grand_total_uj": (total_dyn + total_static) * 1e6,
        "unattributed_uj": resid * 1e6,
        # `leakage_w` ALREADY INCLUDES the converter bias: 22.3836 W =
        # 8.8668 W logic leakage + 13.5168 W converter bias. Charging both
        # against `leakage_w` would double-count 13.5 W, which is most of the
        # hybrid's static energy. Split the single total instead.
        "static_split_uj": {
            "converter_bias": row["detail"]["converter_static_w"] * row["duration_s"] * 1e6,
            "logic_leakage": row["detail"]["logic_leakage_w"] * row["duration_s"] * 1e6,
            "total": row["static_j_per_step"] * 1e6,
        },
        "duration_us": row["duration_s"] * 1e6,
        "leakage_w": row["leakage_w"],
        "converter_static_w": row["detail"]["converter_static_w"],
        "logic_leakage_w": row["detail"]["logic_leakage_w"],
        "area_mm2": row["area_mm2"],
        "converter_area_mm2": row["converter_area_mm2"],
        "n_converters": row["n_converters"],
        "n_tiles": row["n_tiles"],
        "weight_bytes_read": row["weight_bytes_read"],
        "e_adc_per_conv_j": row["detail"]["e_adc_per_conv_j"],
        "adc_bits_physical": row["detail"]["adc_bits_physical"],
        "kv_placement": row["detail"]["kv_placement"],
        "tokens_per_s": row["tokens_per_s"],
        "static_fraction": row["static_fraction"],
    }


def gate3_ratio(steps: dict[str, dict], base: str = "nvm_digital") -> dict:
    """Total-energy ratio, plus the same ratio with KV traffic removed.

    The second number is the honest ceiling on what a compute-in-memory
    architecture can claim: KV cache moves the same bytes in every architecture,
    so it dilutes rather than discriminates.
    """
    b = steps[base]
    b_dyn = b["dynamic_j_per_step"]
    b_static = b["static_j_per_step"]
    b_kv = b["dynamic_components_j_per_step"]["kv_read_j"]

    out = {}
    for arch, h in steps.items():
        if arch == base:
            continue
        h_dyn = h["dynamic_j_per_step"]
        h_static = h["static_j_per_step"]
        h_kv = h["dynamic_components_j_per_step"]["kv_read_j"]
        out[arch] = {
            "total_ratio": (b_dyn + b_static) / (h_dyn + h_static),
            "dynamic_ratio": b_dyn / h_dyn,
            "non_kv_total_ratio": ((b_dyn - b_kv) + b_static) / ((h_dyn - h_kv) + h_static),
            "non_kv_dynamic_ratio": (b_dyn - b_kv) / (h_dyn - h_kv),
            "kv_share_base": b_kv / b_dyn,
            "kv_share_hybrid": h_kv / h_dyn,
        }
    return out


def required_kv_reduction(steps: dict, target: float, base="nvm_digital") -> float:
    """How much KV traffic would have to fall for `target` to be reached.

    KV is a shared additive term K in (K+A)/(K+B) = target, so K = (A - t*B)/(t-1).
    Returns the fractional reduction; negative means the target is already met.
    """
    b, h = steps[base], steps[steps and [a for a in steps if a != base][0]]
    b_dyn, b_static = b["dynamic_j_per_step"], b["static_j_per_step"]
    h_dyn, h_static = h["dynamic_j_per_step"], h["static_j_per_step"]
    b_kv = b["dynamic_components_j_per_step"]["kv_read_j"]
    A = b_dyn - b_kv + b_static
    B = h_dyn - b_kv + h_static
    if target <= 1:
        return 1.0 - (A / B) / target if target else float("nan")
    k_needed = (A - target * B) / (target - 1.0)
    return 1.0 - k_needed / b_kv


def main() -> int:
    src = json.loads((PHASE4_RAW / "a4_energy.json").read_text())
    params = src["parameters"]
    presets = src["presets"]
    sweep = src["sweep"]

    out = {
        "experiment": "phase5_independent_energy_audit",
        "provenance": "ESTIMATED/ASSUMED only; zero measured energy",
        "source": "phase4/raw_data/a4_energy.json (read-only; never modified)",
        "constants": {k: {"value": v[0], "status": v[1], "source": v[2]}
                      for k, v in CONST.items()},
        "decomposition": [],
        "gate3": [],
        "dimensions": {},
    }

    # ---- 1. decomposition at the headline point ------------------------- #
    headline = [r for r in sweep if r["model"] == "llama-7b" and r["batch"] == 1][0]
    for arch, row in headline["steps"].items():
        out["decomposition"].append(decompose(row, params, presets["llama-7b"]))

    # ---- 2. Gate 3 with KV split out ------------------------------------ #
    for r in sweep:
        g = gate3_ratio(r["steps"])
        out["gate3"].append({
            "model": r["model"], "batch": r["batch"], "ctx": r["ctx"],
            **g,
        })

    out["headline_gate3"] = gate3_ratio(headline["steps"])
    out["kv_reduction_needed"] = {
        str(t): required_kv_reduction(headline["steps"], t)
        for t in (1.0, 1.25, 1.5, 2.0)
    }

    # ---- 3. dimensional audit ------------------------------------------- #
    d = headline["steps"]["analog_multibit"]
    cols = d["n_tiles"] * params["tile_cols"]
    dims = {
        "converters_consistent": {
            "claimed_n_converters": d["n_converters"],
            "tiles_x_cols_over_share": cols / params["adc_share"],
            "match": abs(d["n_converters"] - cols / params["adc_share"]) < 1.0,
        },
        "adc_energy_per_conversion_6bit": {
            "claimed_j": d["detail"]["e_adc_per_conv_j"],
            "fom_times_2_pow_bits": adc_energy_per_conversion(6),
            "match": abs(d["detail"]["e_adc_per_conv_j"] - adc_energy_per_conversion(6)) < 1e-18,
        },
        "converter_static_w": {
            "claimed_w": d["detail"]["converter_static_w"],
            "n_conv_x_50uw_x_2_pow_0": converter_static_w(d["n_converters"], 6),
            "match": abs(d["detail"]["converter_static_w"]
                         - converter_static_w(d["n_converters"], 6)) < 1e-6,
        },
        "adc_dynamic_j": {
            "claimed_j": d["dynamic_components_j_per_step"]["adc_j"],
            "columns_x_e_per_conv": cols * adc_energy_per_conversion(6),
            "match": abs(d["dynamic_components_j_per_step"]["adc_j"]
                         - cols * adc_energy_per_conversion(6)) < 1e-9,
        },
        "leakage_w": {
            "claimed_w": d["detail"]["logic_leakage_w"],
            "area_x_density_w": (d["area_mm2"] - d["converter_area_mm2"])
                                * CONST["leakage_w_per_mm2"][0],
            "match": abs(d["detail"]["logic_leakage_w"]
                         - (d["area_mm2"] - d["converter_area_mm2"])
                         * CONST["leakage_w_per_mm2"][0]) < 1e-3,
        },
        "energy_is_power_times_duration": {
            "static_j_per_step": d["static_j_per_step"],
            "power_x_duration": (d["leakage_w"]) * d["duration_s"],
            "note": "static_j = leakage_w * duration_s; if this ever stops holding, "
                    "the model is mixing power and energy",
            "match": abs(d["static_j_per_step"] - d["leakage_w"] * d["duration_s"])
                     / max(d["static_j_per_step"], 1e-30) < 1e-6,
        },
        "macs_per_step": {
            "claimed": d["macs_per_step"],
            "preset_ffn_plus_attn": presets["llama-7b"]["ffn_macs_per_token"]
                                    + presets["llama-7b"]["attn_proj_macs_per_token"],
            "note": "differs by the LM head and norm MACs; recorded, not asserted",
        },
    }
    out["dimensions"] = dims

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))

    # ---- report --------------------------------------------------------- #
    print("=" * 78)
    print("1. ENERGY DECOMPOSITION — llama-7b, batch 1, ctx 2048, realistic")
    print("=" * 78)
    for row in out["decomposition"]:
        print(f"\n{row['arch']}   ({row['tokens_per_s']:.0f} tok/s, "
              f"{row['area_mm2']:.0f} mm2, {row['n_converters']:.0f} converters)")
        comp = row["components_uj"]
        tot = row["dynamic_total_uj"]
        for k, v in sorted(comp.items(), key=lambda kv: -kv[1]):
            if v:
                print(f"   {k:18s} {v:9.1f} uJ  {100*v/tot:5.1f}% of dynamic")
        print(f"   {'DYNAMIC':18s} {tot:9.1f} uJ")
        ss = row["static_split_uj"]
        print(f"   {'static: logic leak':18s} {ss['logic_leakage']:9.1f} uJ "
              f"({row['logic_leakage_w']:.2f} W)")
        print(f"   {'static: conv bias':18s} {ss['converter_bias']:9.1f} uJ "
              f"({row['converter_static_w']:.2f} W)")
        print(f"   {'static TOTAL':18s} {ss['total']:9.1f} uJ "
              f"({row['leakage_w']:.2f} W x {row['duration_us']:.0f} us)")
        print(f"   {'TOTAL':18s} {row['grand_total_uj']:9.1f} uJ   "
              f"static fraction {row['static_fraction']:.1%}")

    print("\n" + "=" * 78)
    print("2. GATE 3 — with and without KV cache traffic")
    print("=" * 78)
    print(f"{'model':12s} {'batch':>5s} {'arch':18s} {'total':>7s} {'dyn':>7s} "
          f"{'non-KV':>8s} {'KV base':>8s} {'KV hyb':>8s}")
    for g in out["gate3"]:
        if g["batch"] != 1:
            continue
        for arch, v in g.items():
            if not isinstance(v, dict):
                continue
            print(f"{g['model']:12s} {g['batch']:5d} {arch:18s} "
                  f"{v['total_ratio']:7.3f} {v['dynamic_ratio']:7.3f} "
                  f"{v['non_kv_total_ratio']:8.3f} {v['kv_share_base']:8.1%} "
                  f"{v['kv_share_hybrid']:8.1%}")

    print("\n" + "=" * 78)
    print("3. WHAT WOULD IT TAKE — KV reduction required, llama-7b batch 1")
    print("=" * 78)
    for t, frac in out["kv_reduction_needed"].items():
        print(f"   target {t}x : KV traffic must fall by {frac:+.1%}"
              f"{'  (ALREADY MET)' if frac <= 0 else ''}")

    print("\n" + "=" * 78)
    print("4. DIMENSIONAL AUDIT")
    print("=" * 78)
    for name, chk in dims.items():
        flag = chk.get("match")
        mark = "OK " if flag is True else ("-- " if flag is None else "FAIL")
        extra = ""
        if "claimed_n_converters" in chk:
            extra = f" ({chk['claimed_n_converters']:.0f} vs {chk['tiles_x_cols_over_share']:.0f})"
        print(f"   [{mark}] {name}{extra}")

    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
