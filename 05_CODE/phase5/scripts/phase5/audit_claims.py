"""Agent D — targeted checks on the coordinator's six claims.

Each function answers ONE claim from the audit brief with arithmetic that does
not go through `agent4_energy`.  Results go to raw_data/phase5/d_claims.json.

Run:  /home/meth/norn/py scripts/phase5/audit_claims.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_energy_chain as A  # local, does not import agent4_energy

PHASE5 = Path(__file__).resolve().parents[2]
PHASE4 = PHASE5.parent / "phase4"
OUT = PHASE5 / "raw_data" / "phase5" / "d_claims.json"

A4 = json.loads((PHASE4 / "raw_data" / "a4_energy.json").read_text())
KV2048 = A.P.kv_bytes(2048, 1, 4) * 1.01
EKW = A.e_cell_from_artifact(
    next(r for r in A4["sweep"] if r["model"] == "llama-7b" and r["batch"] == 1))
T_SETTLE = 2.2 * (512 * A.R_WIRE_COL_OHM) * (512 * A.C_DEVICE_F)


def step(**kw):
    kw.setdefault("ekw", EKW)
    kw.setdefault("t_settle", T_SETTLE)
    return A.step(**kw)


def row7b():
    return next(r for r in A4["sweep"]
                if r["model"] == "llama-7b" and r["batch"] == 1 and r["ctx"] == 2048)


def claim1_leakage_includes_converter() -> dict:
    """Is Phase-4 `leakage_w` already logic + converter bias?"""
    r = row7b()["steps"]["analog_multibit"]
    det = r["detail"]
    logic = det["logic_leakage_w"]
    conv = det["converter_static_w"]
    return {
        "claim": "leakage_w already includes converter bias (22.3836 = 8.8668 + 13.5168)",
        "artifact_leakage_w": r["leakage_w"],
        "artifact_logic_leakage_w": logic,
        "artifact_converter_static_w": conv,
        "logic_plus_converter": logic + conv,
        "residual_w": r["leakage_w"] - (logic + conv),
        "holds": abs(r["leakage_w"] - (logic + conv)) < 1e-9,
        "static_j_equals_leakage_times_duration":
            abs(r["static_j_per_step"] - r["leakage_w"] * r["duration_s"]) < 1e-12,
        # if converter were double-counted:
        "what_double_count_would_be_w": r["leakage_w"] + conv,
        "what_double_count_would_be_mj":
            (r["leakage_w"] + conv) * r["duration_s"] * 1e3,
        "shipped_mj": r["static_j_per_step"] * 1e3,
        "n_converters": r["n_converters"],
        "conv_bias_check_50uw_each": r["n_converters"] * 50e-6,
    }


def claim2_weight_bits_at_gate3() -> dict:
    """Was the a4_energy.json sweep really run at weight_bits == 4?"""
    params = A4["parameters"]
    rows = A4["sweep"]
    detail_bits = {r["steps"]["nvm_digital"]["detail"]["weight_bits_read"] for r in rows}
    return {
        "claim": "Gate 3 was computed at weight_bits=4",
        "parameters_weight_bits": params["weight_bits"],
        "weight_bits_read_values_across_sweep": sorted(detail_bits),
        # independent: recompute base weight_read at 4 and 8 bits and see which
        # one the artifact matches
        "artifact_base_weight_read_uj": row7b()["steps"]["nvm_digital"]
        ["dynamic_components_j_per_step"]["weight_read_j"] * 1e6,
        "independent_at_4bit_uj": A.P.weight_bytes(4) * 8 * A.E_NVM_BIT * 1e6,
        "independent_at_8bit_uj": A.P.weight_bytes(8) * 8 * A.E_NVM_BIT * 1e6,
        "matches_4bit": abs(row7b()["steps"]["nvm_digital"]
                            ["dynamic_components_j_per_step"]["weight_read_j"]
                            - A.P.weight_bytes(4) * 8 * A.E_NVM_BIT) < 1e-9,
        "matches_8bit": abs(row7b()["steps"]["nvm_digital"]
                            ["dynamic_components_j_per_step"]["weight_read_j"]
                            - A.P.weight_bytes(8) * 8 * A.E_NVM_BIT) < 1e-9,
        "ratio_matches_8_over_4": (row7b()["steps"]["nvm_digital"]
                                   ["dynamic_components_j_per_step"]["weight_read_j"]
                                   / (A.P.weight_bytes(4) * 8 * A.E_NVM_BIT)),
    }


def claim3_int8_mechanism() -> dict:
    """Which terms move between INT4 and INT8, in which direction, how much."""
    b4 = step(table="digital", bits=4, ctx=2048)
    b8 = step(table="digital", bits=8, ctx=2048)
    h4 = step(table="multibit", bits=4, ctx=2048)
    h8 = step(table="multibit", bits=8, ctx=2048)
    r4 = b4["total_j"] / h4["total_j"]
    r8 = b8["total_j"] / h8["total_j"]

    # decompose the RATIO change into (a) digital arm got worse, (b) hybrid got worse
    # ratio = B/H ; d(ratio) = dB/H - B/H^2 dH
    dB = b8["total_j"] - b4["total_j"]
    dH = h8["total_j"] - h4["total_j"]
    from_digital = dB / h4["total_j"]
    from_hybrid = -(b4["total_j"] / h4["total_j"] ** 2) * dH

    b4c, b8c = b4["components"], b8["components"]
    h4c, h8c = h4["components"], h8["components"]
    return {
        "claim": "INT8 raises the 7B ratio from 1.383 to 2.227",
        "ratio_int4": r4,
        "ratio_int8": r8,
        "delta": r8 - r4,
        "delta_claimed": 0.8439150362724934,
        "delta_matches": abs((r8 - r4) - 0.8439150362724934) < 1e-6,
        "digital_arm": {
            "total_int4_mj": b4["total_j"] * 1e3,
            "total_int8_mj": b8["total_j"] * 1e3,
            "delta_mj": dB * 1e3,
            "weight_read_int4_mj": b4c["weight_read_j"] * 1e3,
            "weight_read_int8_mj": b8c["weight_read_j"] * 1e3,
            "static_int4_mj": b4["static_j"] * 1e3,
            "static_int8_mj": b8["static_j"] * 1e3,
            "area_int4_mm2": b4["area_mm2"],
            "area_int8_mm2": b8["area_mm2"],
            "leakage_int4_w": b4["leakage_w"],
            "leakage_int8_w": b8["leakage_w"],
            "frac_of_delta_from_static": ((b8["static_j"] - b4["static_j"]) / dB),
            "frac_of_delta_from_weight_read":
                ((b8c["weight_read_j"] - b4c["weight_read_j"]) / dB),
        },
        "hybrid_arm": {
            "total_int4_mj": h4["total_j"] * 1e3,
            "total_int8_mj": h8["total_j"] * 1e3,
            "delta_mj": dH * 1e3,
            "weight_read_int4_mj": h4c["weight_read_j"] * 1e3,
            "weight_read_int8_mj": h8c["weight_read_j"] * 1e3,
            "area_int4_mm2": h4["area_mm2"],
            "area_int8_mm2": h8["area_mm2"],
            "n_cells_from_devices_per_weight": "width-independent (n_tiles*R*C*dev)",
            "static_int4_mj": h4["static_j"] * 1e3,
            "static_int8_mj": h8["static_j"] * 1e3,
        },
        "ratio_change_attribution": {
            "from_digital_arm_worsening": from_digital,
            "from_hybrid_arm_worsening": from_hybrid,
            "sum_check": from_digital + from_hybrid,
        },
    }


def claim4_kv() -> dict:
    kv = A.P.kv_bytes(2048, 1, 4)
    import math
    need_ctx = 200e6 / A.P.kv_bytes_per_token(4)
    h = step(table="multibit", bits=4, ctx=2048, kv_budget=KV2048)
    h_spill = step(table="multibit", bits=4, ctx=2048)
    h4096 = step(table="multibit", bits=4, ctx=4096, kv_budget=A.P.kv_bytes(4096, 1, 4) * 1.01)
    b = step(table="digital", bits=4, ctx=2048, kv_budget=KV2048)
    b_spill = step(table="digital", bits=4, ctx=2048)
    return {
        "claim": "KV 268 MB > 200 MB budget caused the 1.383",
        "kv_bytes": kv,
        "kv_MB": kv / 1e6,
        "reported_MB": 268.4,
        "matches": abs(kv / 1e6 - 268.4) < 0.05,
        "max_ctx_under_budget": need_ctx,
        "ratio_with_kv_on_chip": b["total_j"] / h["total_j"],
        "ratio_with_kv_spilled": b_spill["total_j"] / h_spill["total_j"],
        "claimed_on_chip_ratio": 2.197286786354786,
        "hybrid_area_on_chip_mm2": h["area_mm2"],
        "claimed_716_mm2": abs(h["area_mm2"] - 716) < 2,
        "ctx4096_area_mm2": h4096["area_mm2"],
        "ctx4096_exceeds_858": h4096["area_mm2"] > 858,
        # WHO pays: the ratio rises partly because the baseline got WORSE
        "baseline_total_spilled_mj": b_spill["total_j"] * 1e3,
        "baseline_total_onchip_mj": b["total_j"] * 1e3,
        "hybrid_total_spilled_mj": h_spill["total_j"] * 1e3,
        "hybrid_total_onchip_mj": h["total_j"] * 1e3,
        "baseline_delta_mj": (b["total_j"] - b_spill["total_j"]) * 1e3,
        "hybrid_delta_mj": (h["total_j"] - h_spill["total_j"]) * 1e3,
        "baseline_area_growth_mm2": b["area_mm2"] - b_spill["area_mm2"],
        "hybrid_area_growth_mm2": h["area_mm2"] - h_spill["area_mm2"],
    }


def claim5_fom() -> dict:
    """Is ADC FoM really irrelevant, and does it touch anything but adc_j?"""
    rows = []
    for fom in (5e-15, 5e-14, 5e-13, 5e-12, 5e-11):
        A.FOM_ADC = fom
        s = step(table="multibit", bits=4, ctx=2048)
        b = step(table="digital", bits=4, ctx=2048)
        rows.append({
            "fom_j": fom,
            "adc_uj": s["components"]["adc_j"] * 1e6,
            "tia_uj": s["components"]["tia_j"] * 1e6,
            "conv_w": s["conv_w"],
            "leak_w": s["leakage_w"],
            "area_mm2": s["area_mm2"],
            "duration_us": s["duration_s"] * 1e6,
            "static_mj": s["static_j"] * 1e3,
            "dynamic_mj": s["dynamic_j"] * 1e3,
            "ratio": b["total_j"] / s["total_j"],
        })
    A.FOM_ADC = 50e-15
    base = rows[1]
    lo, hi = rows[0], rows[-1]
    return {
        "claim": "ADC FoM is irrelevant: 0.7% over a 100x range",
        "rows": rows,
        "ratio_range": [lo["ratio"], hi["ratio"]],
        "ratio_spread_frac": (max(r["ratio"] for r in rows)
                              - min(r["ratio"] for r in rows)) / base["ratio"],
        "adc_share_of_dynamic_at_baseline": base["adc_uj"] / (base["dynamic_mj"] * 1e3),
        "conv_static_invariant_to_fom": len({round(r["conv_w"], 12) for r in rows}) == 1,
        "leak_w_invariant_to_fom": len({round(r["leak_w"], 12) for r in rows}) == 1,
        "tia_varies_with_fom": (lo["tia_uj"], hi["tia_uj"]),
        "duration_varies_with_fom": (lo["duration_us"], hi["duration_us"]),
        "NOTE": (
            "fom_adc_j enters THREE places, not one: adc_j directly, t_conv = "
            "fom*2^bits/adc_power_w (line 664), hence TIA energy (line 884) and "
            "analog latency (line 923), hence static_j. The invariance is "
            "empirical (those terms are small), not structural."
        ),
    }


def claim6_sharing() -> dict:
    """Does sharing R change conversions, or only converters?"""
    rows = []
    for share in (1, 8, 32, 128, 512):
        s = step(table="multibit", bits=4, ctx=2048, share=share)
        rows.append({
            "share": share,
            "adc_mj": s["components"]["adc_j"] * 1e3,
            "n_converters": s["n_converters"],
            "conv_w": s["conv_w"],
            "conv_area_mm2": s["conv_area_mm2"],
            "area_mm2": s["area_mm2"],
            "static_mj": s["static_j"] * 1e3,
            "dynamic_mj": s["dynamic_j"] * 1e3,
            "duration_us": s["duration_s"] * 1e6,
            "n_tiles": s["n_tiles"],
        })
    adc = [round(r["adc_mj"], 12) for r in rows]
    return {
        "claim": "sharing cuts area+static but NOT conversions, so adc_j is invariant",
        "rows": rows,
        "adc_energy_invariant": len(set(adc)) == 1,
        "n_converters_ratio_512_vs_1": rows[0]["n_converters"] / rows[-1]["n_converters"],
        "conv_static_ratio_512_vs_1": rows[0]["conv_w"] / rows[-1]["conv_w"],
        "latency_scales_with_share": rows[-1]["duration_us"] / rows[0]["duration_us"],
        "columns_per_tile": 512,
    }


def claim7_min_R() -> dict:
    """Is 45 the true minimum R, or just the smallest sampled?"""
    rows = []
    for share in range(36, 52):
        s = step(table="multibit", bits=4, ctx=2048, share=share)
        b = step(table="digital", bits=4, ctx=2048)
        rows.append({"share": share, "ratio": b["total_j"] / s["total_j"],
                     "area_mm2": s["area_mm2"]})
    passing = [r["share"] for r in rows if r["ratio"] >= 1.5 and r["area_mm2"] <= 858]
    # linear interpolation of the crossing between the bracketing sampled points
    lo = next(r for r in rows if r["share"] == 40)
    hi = next(r for r in rows if r["share"] == 48)
    cross = 40 + (1.5 - lo["ratio"]) * (48 - 40) / (hi["ratio"] - lo["ratio"])
    return {
        "claim": "min_R_pass_and_fit_7b == 45",
        "rows": rows,
        "smallest_integer_passing": min(passing) if passing else None,
        "interpolated_crossing": cross,
        "coordinator_reported": 45,
        "is_true_minimum": (min(passing) == 45) if passing else None,
    }


def main() -> int:
    out = {
        "experiment": "agent_d_claim_checks",
        "provenance": "ARITHMETIC over ESTIMATED/ASSUMED constants; no measured energy",
        "method": "independent re-implementation; agent4_energy not imported",
        "c1_leakage": claim1_leakage_includes_converter(),
        "c2_weight_bits": claim2_weight_bits_at_gate3(),
        "c3_int8": claim3_int8_mechanism(),
        "c4_kv": claim4_kv(),
        "c5_fom": claim5_fom(),
        "c6_sharing": claim6_sharing(),
        "c7_min_R": claim7_min_R(),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))

    print("=" * 78)
    print("C1  leakage_w already includes converter bias")
    print("=" * 78)
    print(json.dumps({k: v for k, v in out["c1_leakage"].items() if k != "claim"}, indent=1))
    print("\nC2  Gate 3 at weight_bits=4")
    print(json.dumps({k: v for k, v in out["c2_weight_bits"].items() if k != "claim"}, indent=1))
    print("\nC3  INT8 mechanism")
    print(json.dumps(out["c3_int8"], indent=1))
    print("\nC4  KV")
    print(json.dumps({k: v for k, v in out["c4_kv"].items() if k != "claim"}, indent=1))
    print("\nC5  FoM")
    for r in out["c5_fom"]["rows"]:
        print(f"  fom {r['fom_j']:.0e}  adc {r['adc_uj']:9.2f}uJ tia {r['tia_uj']:8.2f}uJ "
              f"convW {r['conv_w']:8.3f} dur {r['duration_us']:8.2f}us ratio {r['ratio']:.5f}")
    print("  spread frac:", out["c5_fom"]["ratio_spread_frac"])
    print("  tia varies:", out["c5_fom"]["tia_varies_with_fom"])
    print("  duration varies:", out["c5_fom"]["duration_varies_with_fom"])
    print("\nC6  sharing")
    for r in out["c6_sharing"]["rows"]:
        print(f"  R={r['share']:4d} adc {r['adc_mj']:.6f}mJ nconv {r['n_converters']:7d} "
              f"convW {r['conv_w']:8.3f} area {r['area_mm2']:7.1f} dur {r['duration_us']:8.2f}")
    print("  adc invariant:", out["c6_sharing"]["adc_energy_invariant"])
    print("\nC7  min R")
    for r in out["c7_min_R"]["rows"]:
        print(f"  R={r['share']:3d} ratio {r['ratio']:.5f} area {r['area_mm2']:.1f}"
              f" {'PASS' if r['ratio'] >= 1.5 and r['area_mm2'] <= 858 else ''}")
    print("  smallest passing:", out["c7_min_R"]["smallest_integer_passing"],
          " interpolated crossing:", round(out["c7_min_R"]["interpolated_crossing"], 3),
          " reported:", out["c7_min_R"]["coordinator_reported"])
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
