"""Agent D — attacks on the two coordinator headline numbers' robustness.

(a) `min_R_pass_and_fit_7b == 45`: is 45 the true minimum, or the smallest
    sampled point?  The converter count is `n_tiles*ceil(cols/share)`, i.e. a
    STEP function of share, so linear interpolation across it is invalid.
(b) The KV-on-chip ratio 2.197 rests on `sram_mm2_per_mb = 1.0`.  That is 0.125
    um^2/bit, about 26x more pessimistic than a 28 nm 6T bitcell (6*0.028^2 =
    0.0047 um^2).  If SRAM is that pessimistic, the area (and therefore the
    leakage that drives the ratio) is dominated by an assumption.

Run:  /home/meth/norn/py scripts/phase5/audit_sensitivity.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_energy_chain as A

PHASE5 = Path(__file__).resolve().parents[2]
PHASE4 = PHASE5.parent / "phase4"
OUT = PHASE5 / "raw_data" / "phase5" / "d_sensitivity.json"

A4 = json.loads((PHASE4 / "raw_data" / "a4_energy.json").read_text())
EKW = A.e_cell_from_artifact(
    next(r for r in A4["sweep"] if r["model"] == "llama-7b" and r["batch"] == 1))
T_SETTLE = 2.2 * (512 * A.R_WIRE_COL_OHM) * (512 * A.C_DEVICE_F)
KV2048 = A.P.kv_bytes(2048, 1, 4) * 1.01


def step(**kw):
    kw.setdefault("ekw", EKW)
    kw.setdefault("t_settle", T_SETTLE)
    return A.step(**kw)


def share_quantisation() -> dict:
    rows = []
    for share in range(1, 65):
        h = step(table="multibit", bits=4, ctx=2048, share=share)
        b = step(table="digital", bits=4, ctx=2048)
        rows.append({"share": share, "ratio": b["total_j"] / h["total_j"],
                     "n_converters": h["n_converters"],
                     "effective_share": 512.0 / (h["n_converters"] / h["n_tiles"])})
    passing = [r for r in rows if r["ratio"] >= 1.5 and h["area_mm2"] <= 858]
    first = next(r for r in rows if r["ratio"] >= 1.5)
    # the coordinator's sampled grid
    by_share = {r["share"]: r for r in rows}
    grid = [g for g in [8, 16, 32, 45, 64, 96, 128, 256] if g in by_share]
    grid_pass = [g for g in grid if by_share[g]["ratio"] >= 1.5]
    return {
        "true_first_passing_share": first["share"],
        "true_first_passing_ratio": first["ratio"],
        "coordinator_reported": 45,
        "smallest_sampled_grid_point_that_passes": min(grid_pass),
        "error_abs": 45 - first["share"],
        "error_frac": (45 - first["share"]) / first["share"],
        "linear_interpolation_is_invalid_because":
            "n_converters = n_tiles*ceil(cols/share); ratio is piecewise constant "
            "in share, so interpolating between grid points reports a share that "
            "is not a step boundary",
        "steps_near_crossing": [r for r in rows if 38 <= r["share"] <= 50],
    }


def sram_density() -> dict:
    rows = []
    # 0.0047 um^2/bit = 6F^2 at 28nm -> mm^2 per MB:
    #   8e6 bit * 0.0047 um^2 = 3.76e4 um^2 = 0.0376 mm^2
    for dens, label in ((1.0, "model default (0.125 um^2/bit)"),
                        (0.25, "4x denser"),
                        (0.05, "20x denser"),
                        (0.0376, "6F^2 28nm 6T bitcell"),
                        (0.0, "free (unphysical, bracket only)")):
        A.SRAM_MM2_PER_MB = dens
        h = step(table="multibit", bits=4, ctx=2048, kv_budget=KV2048)
        b = step(table="digital", bits=4, ctx=2048, kv_budget=KV2048)
        hs = step(table="multibit", bits=4, ctx=2048)
        bs = step(table="digital", bits=4, ctx=2048)
        rows.append({
            "sram_mm2_per_mb": dens, "label": label,
            "um2_per_bit": dens * 1e6 / 8e6,
            "ratio_on_chip": b["total_j"] / h["total_j"],
            "hybrid_area_mm2": h["area_mm2"],
            "base_area_mm2": b["area_mm2"],
            "hybrid_leak_w": h["leakage_w"],
            "base_leak_w": b["leakage_w"],
            "baseline_total_mj": b["total_j"] * 1e3,
            "hybrid_total_mj": h["total_j"] * 1e3,
            "ratio_spill_for_reference": bs["total_j"] / hs["total_j"],
        })
    A.SRAM_MM2_PER_MB = 1.0
    vals = [r["ratio_on_chip"] for r in rows[:-1]]
    return {
        "rows": rows,
        "on_chip_ratio_range": [min(vals), max(vals)],
        "headline_2p197_robust": (max(vals) - min(vals)) / 2.197 < 0.10,
        "note": (
            "sram_mm2_per_mb=1.0 is 0.125 um^2/bit. A 28 nm 6T bitcell is "
            "6*0.028^2 = 0.0047 um^2/bit, i.e. 0.0376 mm^2/MB -- 26x denser. "
            "The Phase-4 default is therefore pessimistic by ~26x, and the "
            "KV-on-chip ratio and area both move a lot with it."),
    }


def int8_device_coherence() -> dict:
    """INT8 at analog_devices_per_weight=2 vs the coordinator's own DEVICE_NOTE."""
    rows = []
    for dev in (2, 4, 8, 16):
        h = step(table="multibit", bits=8, ctx=2048, dev_per_weight=dev)
        hs = step(table="multibit", bits=8, ctx=2048, dev_per_weight=dev,
                  kv_budget=KV2048)
        b = step(table="digital", bits=8, ctx=2048)
        rows.append({
            "devices_per_weight": dev,
            "int8_ratio_kv_spilled": b["total_j"] / h["total_j"],
            "int8_area_kv_spilled_mm2": h["area_mm2"],
            "int8_ratio_kv_onchip": b["total_j"] / hs["total_j"],
            "int8_area_kv_onchip_mm2": hs["area_mm2"],
            "fits_reticle_spilled": h["area_mm2"] <= 858,
            "fits_reticle_onchip": hs["area_mm2"] <= 858,
        })
    return {
        "rows": rows,
        "coordinator_device_note":
            "dev=2 -> 'one differential pair, ~16 levels (4-bit only)'; "
            "dev=16 -> 'eight differential pairs = full bit-sliced INT8'",
        "headline_int8_ratio": 2.2268032690846136,
        "headline_measured_at_dev": 2,
        "note": (
            "The +0.844 headline is computed at dev=2, which the coordinator's "
            "own DEVICE_NOTE says represents 4 bits, not 8. The combination "
            "(weight_bits=8, analog_devices_per_weight=2) has no physical "
            "correspondence in the model's own vocabulary."),
    }


def main() -> int:
    out = {
        "experiment": "agent_d_robustness_checks",
        "provenance": "ARITHMETIC over ESTIMATED/ASSUMED constants",
        "share_quantisation": share_quantisation(),
        "sram_density": sram_density(),
        "int8_device_coherence": int8_device_coherence(),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))

    q = out["share_quantisation"]
    print("=" * 74)
    print("(a) min R for Gate 3 -- step function, not continuous")
    print("=" * 74)
    print(f"  true first share passing: {q['true_first_passing_share']} "
          f"(ratio {q['true_first_passing_ratio']:.5f})")
    print(f"  coordinator reported:     {q['coordinator_reported']}")
    print(f"  smallest sampled grid pt: {q['smallest_sampled_grid_point_that_passes']}")
    for r in q["steps_near_crossing"]:
        print(f"    R={r['share']:3d} nconv={r['n_converters']:6d} "
              f"eff={r['effective_share']:6.2f} ratio={r['ratio']:.5f}")

    print("\n" + "=" * 74)
    print("(b) KV-on-chip ratio vs SRAM density assumption")
    print("=" * 74)
    for r in out["sram_density"]["rows"]:
        print(f"  {r['sram_mm2_per_mb']:8.4f} mm2/MB ({r['um2_per_bit']:.4f} um2/bit) "
              f"ratio {r['ratio_on_chip']:.4f} hyb {r['hybrid_area_mm2']:7.1f}mm2 "
              f"leak {r['hybrid_leak_w']:7.2f}W  [{r['label']}]")
    print("  range:", [round(v, 4) for v in out["sram_density"]["on_chip_ratio_range"]],
          " robust:", out["sram_density"]["headline_2p197_robust"])

    print("\n" + "=" * 74)
    print("(c) INT8 at devices_per_weight 2/4/8/16")
    print("=" * 74)
    for r in out["int8_device_coherence"]["rows"]:
        print(f"  dev={r['devices_per_weight']:2d} spill ratio {r['int8_ratio_kv_spilled']:.4f} "
              f"area {r['int8_area_kv_spilled_mm2']:7.1f} "
              f"{'FIT' if r['fits_reticle_spilled'] else 'NO FIT'} | "
              f"onchip ratio {r['int8_ratio_kv_onchip']:.4f} "
              f"area {r['int8_area_kv_onchip_mm2']:7.1f} "
              f"{'FIT' if r['fits_reticle_onchip'] else 'NO FIT'}")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
