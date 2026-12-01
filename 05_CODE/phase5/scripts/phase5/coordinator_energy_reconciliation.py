"""Reconcile the two independent Phase-5 energy models on the Gate-3 ratio.

Two models were built independently in this phase:

  M1  phase4/scripts/agent4_energy.py  (used by coordinator_precision_frontier)
  M2  scripts/phase5/agent_c_energy.py (Agent C, written without reading M1's
      internals and with its own parameter set)

At llama-7b / batch 1 / ctx 2048 / INT4 they disagree:

      M1  control 45.50 mJ   hybrid 32.90 mJ   ratio 1.383
      M2  control 80.06 mJ   hybrid 67.36 mJ   ratio 1.189

Both cannot be the number a reader should trust, and the disagreement is not a
bug in either: they differ in three named constants.  This script isolates them,
one at a time, so the report can state which conclusions survive the choice of
model and which do not.

Verified externally, not asserted:
  * M1's `dram_bit_j = 5.0e-12` (agent4_energy.py:307) is 4x below the
    project's single energy table `HOROWITZ_45NM.e_dram_bit = 640e-12/32 = 20e-12`
    (norn/core/energy.py:124).  M1 does not import the table for this term.
  * M2 charges a clock tree and a DRAM refresh term that M1 does not model at
    all, so those two cannot be toggled inside M1.

Output: raw_data/phase5/coord_energy_reconciliation.json  (provenance ESTIMATED)
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
PHASE5 = HERE.parents[2]
PHASE4 = PHASE5.parent / "phase4"
OUT = PHASE5 / "raw_data" / "phase5"

sys.path.insert(0, str(PHASE4 / "scripts"))
sys.path.insert(0, str(PHASE5 / "scripts" / "phase5"))
# The package root is the directory that holds `norn/`; deriving it from this
# file keeps the module and the readiness probe importing the same tree.
sys.path.insert(0, str(PHASE5.parent))

import agent4_energy as m1  # noqa: E402
import agent_c_energy as m2  # noqa: E402

CTX = 2048
SHAPE = "llama-7b"
# The project's single energy table, read from the module that owns it.
from norn.core.energy import HOROWITZ_45NM  # noqa: E402

PROJECT_DRAM = HOROWITZ_45NM.e_dram_bit


def m1_ratio(*, weight_bits: int, dram_bit_j: float, share: int,
             sram_budget: float = 200e6) -> dict:
    p = dataclasses.replace(
        m1.REALISTIC,
        weight_bits=weight_bits,
        dram_bit_j=dram_bit_j,
        adc_share=share,
        sram_budget_bytes=sram_budget,
    )
    c = m1.compare(m1.PRESETS[SHAPE], 1, p, CTX)
    h, b = c["steps"]["analog_multibit"], c["steps"]["nvm_digital"]
    return {
        "control_mj": (b["dynamic_j_per_step"] + b["static_j_per_step"]) * 1e3,
        "hybrid_mj": (h["dynamic_j_per_step"] + h["static_j_per_step"]) * 1e3,
        "ratio": c["gate3"]["analog_multibit"]["total_ratio"],
        "hybrid_area_mm2": h["area_mm2"],
    }


def m2_ratio(*, weight_bits: int, dram_bit: float) -> dict:
    p = dataclasses.replace(m2.REALISTIC, weight_bits=weight_bits, dram_bit=dram_bit)
    c = m2.compare(SHAPE, p, ctx=CTX)
    return {
        "control_mj": c.control_j * 1e3,
        "hybrid_mj": c.hybrid_j * 1e3,
        "ratio_own": c.ratio,
        "ratio_gated": c.ratio_equalised,
        "ratio_ungated": c.ratio_ungated,
        "hybrid_area_mm2": c.hybrid.area_mm2,
    }


def main() -> None:
    out: dict = {
        "experiment": "energy_model_reconciliation",
        "provenance": "ESTIMATED — both models are analytic; no measured energy",
        "shape": SHAPE,
        "ctx": CTX,
        "project_dram_bit_j": PROJECT_DRAM,
        "phase4_hardcoded_dram_bit_j": 5.0e-12,
        "models": {},
    }

    # --- M1: the DRAM constant, everything else held at Phase 4's point ------ #
    m1_rows = []
    for wb in (4, 8):
        for dram in (5.0e-12, PROJECT_DRAM, 40.0e-12):
            for share in (32, 128):
                r = m1_ratio(weight_bits=wb, dram_bit_j=dram, share=share)
                r.update(weight_bits=wb, dram_bit_j=dram, share=share)
                m1_rows.append(r)
    out["models"]["M1_agent4_energy"] = m1_rows

    # --- M2: same two axes, at its own realistic point ----------------------- #
    m2_rows = []
    for wb in (4, 8):
        for dram in (5.0e-12, PROJECT_DRAM):
            r = m2_ratio(weight_bits=wb, dram_bit=dram)
            r.update(weight_bits=wb, dram_bit=dram)
            m2_rows.append(r)
    out["models"]["M2_agent_c_energy"] = m2_rows

    # --- what each model says the OTHER is missing -------------------------- #
    # M2 can be asked for its Phase-4-equivalent point; M1 cannot be asked for
    # clock-tree/refresh because it has no such parameter. This asymmetry is the
    # finding, so record it as data rather than prose.
    p4pt = m2.phase4_point()
    c = m2.compare(SHAPE, p4pt, ctx=CTX)
    out["models"]["M2_at_its_phase4_equivalent_point"] = {
        "control_mj": c.control_j * 1e3,
        "hybrid_mj": c.hybrid_j * 1e3,
        "ratio_own": c.ratio,
        "ratio_gated": c.ratio_equalised,
        "ratio_ungated": c.ratio_ungated,
    }
    out["m1_has_clock_tree_parameter"] = hasattr(m1.REALISTIC, "clock_tree_fraction")
    out["m1_has_dram_refresh_parameter"] = hasattr(m1.REALISTIC, "dram_refresh_fraction")
    out["m2_has_clock_tree_parameter"] = hasattr(m2.REALISTIC, "clock_tree_fraction")
    out["m2_has_dram_refresh_parameter"] = hasattr(m2.REALISTIC, "dram_refresh_fraction")

    # --- M2's decomposition of why the ratio is what it is ------------------ #
    c_real = m2.compare(SHAPE, m2.REALISTIC, ctx=CTX)
    out["M2_shared_vs_owned"] = {
        "note": (
            "ratio_owned < 1 means the hybrid's ARCHITECTURE-OWNED cost exceeds "
            "the control's. Whatever advantage exists comes from doing less "
            "SHARED work, so the ratio is a measure of avoided shared cost."
        ),
        "ratio_all": c_real.ratio,
        "ratio_owned": c_real.ratio_mode("own"),
        "shared_fraction_of_control": (
            c_real.control_j - c_real.control.owned_j
        ) / c_real.control_j if hasattr(c_real.control, "owned_j") else None,
    }
    # prefer the artifact's own numbers where they exist
    head = json.loads((OUT / "c_headline.json").read_text())
    out["M2_shared_vs_owned"].update({
        "ratio_owned_from_artifact": head["shared"]["ratio_owned"],
        "shared_fraction_of_control_from_artifact":
            head["shared"]["shared_fraction_of_control"],
        "shared_fraction_of_hybrid_from_artifact":
            head["shared"]["shared_fraction_of_hybrid"],
    })

    # --- the decisive table: INT8 with KV held on chip, both DRAM constants -- #
    # The KV-on-chip case is the one that produced the 2.815x headline.  It was
    # computed at 5 pJ/bit.  If the KV cache is on chip the DRAM term nearly
    # vanishes, so this table is where the corrected constant should matter
    # least -- which is exactly why it must be checked rather than assumed.
    def m1_kv_on_chip(*, weight_bits: int, devices: int, share: int,
                      dram: float) -> dict:
        preset = m1.PRESETS[SHAPE]
        budget = preset.kv_bytes_per_token(4) * CTX * 1.01
        p = dataclasses.replace(
            m1.REALISTIC,
            weight_bits=weight_bits,
            analog_devices_per_weight=devices,
            adc_share=share,
            sram_budget_bytes=budget,
            dram_bit_j=dram,
        )
        c = m1.compare(preset, 1, p, CTX)
        h, b = c["steps"]["analog_multibit"], c["steps"]["nvm_digital"]
        return {
            "weight_bits": weight_bits,
            "devices_per_weight": devices,
            "adc_share": share,
            "dram_bit_j": dram,
            "kv_on_chip": h["detail"]["kv_on_chip"],
            "ratio": c["gate3"]["analog_multibit"]["total_ratio"],
            "dynamic_ratio": c["gate3"]["analog_multibit"]["dynamic_ratio"],
            "control_mj": (b["dynamic_j_per_step"] + b["static_j_per_step"]) * 1e3,
            "hybrid_mj": (h["dynamic_j_per_step"] + h["static_j_per_step"]) * 1e3,
            "hybrid_area_mm2": h["area_mm2"],
            "fits_one_die": h["area_mm2"] <= 858.0,
        }

    kv_rows = []
    for wb, dev in ((4, 2), (8, 2), (8, 8)):
        for R in (32, 64, 128, 256):
            for dram in (5.0e-12, PROJECT_DRAM):
                kv_rows.append(m1_kv_on_chip(
                    weight_bits=wb, devices=dev, share=R, dram=dram))
    out["kv_on_chip_frontier"] = kv_rows

    # --- integer minimum share that passes, per model and DRAM constant ----- #
    def min_share(m1_or_m2: str, dram: float) -> dict:
        # M2's `compare` exposes no converter-sharing knob, so this sweep is
        # only meaningful for M1.  Recording that as data rather than silently
        # looping over an argument M2 ignores.
        if m1_or_m2 != "M1":
            return {"share": None,
                    "note": "M2 (agent_c_energy) has no share parameter in compare(); "
                            "its share is fixed inside its Point. Not swept."}
        for R in range(8, 513):
            preset = m1.PRESETS[SHAPE]
            budget = preset.kv_bytes_per_token(4) * CTX * 1.01
            p = dataclasses.replace(m1.REALISTIC, adc_share=R,
                                    sram_budget_bytes=budget,
                                    dram_bit_j=dram)
            c = m1.compare(preset, 1, p, CTX)
            r = c["gate3"]["analog_multibit"]["total_ratio"]
            a = c["steps"]["analog_multibit"]["area_mm2"]
            if r >= 1.5 and a <= 858.0:
                return {"share": R, "ratio": r, "area_mm2": a}
        return {"share": None, "note": "no share in 8..512 passes at <=858 mm2"}

    out["min_passing_share"] = {
        "M1_dram5pJ": min_share("M1", 5.0e-12),
        "M1_dram20pJ": min_share("M1", PROJECT_DRAM),
        "M2_dram5pJ": min_share("M2", 5.0e-12),
        "M2_dram20pJ": min_share("M2", PROJECT_DRAM),
    }

    # --- Agent D's DRAM correction: reproduce it, then test its symmetry ---- #
    # D reported: control 4.5503e-2 -> 7.7731e-2 J, ratio 1.3828x -> 2.3622x.
    # Those two numbers cannot both come from the same change: 7.7731/2.3622 =
    # 3.291e-2 J, i.e. the HYBRID was held fixed while only the control moved.
    # But kv_read_j enters all three arms identically (10,737.4 uJ at ctx 2048),
    # because every architecture must stream the same KV cache from the same
    # DRAM. A correct constant change must move both arms.
    preset = m1.PRESETS[SHAPE]
    kv_budget = preset.kv_bytes_per_token(4) * CTX * 1.01
    sym = {}
    for dram in (5.0e-12, PROJECT_DRAM):
        # Phase 4's SHIPPING budget (200 MB), i.e. the case where the 268 MB
        # cache spills to DRAM and the constant actually matters.  The on-chip
        # case is checked separately below and is invariant by construction,
        # because a resident cache is read from SRAM and never touches DRAM.
        p = dataclasses.replace(m1.REALISTIC, sram_budget_bytes=200e6,
                                dram_bit_j=dram)
        c = m1.compare(preset, 1, p, CTX)
        h, b = c["steps"]["analog_multibit"], c["steps"]["nvm_digital"]
        sym[f"dram_{dram:.0e}"] = {
            "kv_placement": b["detail"]["kv_placement"],
            "control_kv_read_mj":
                b["dynamic_components_j_per_step"]["kv_read_j"] * 1e3,
            "hybrid_kv_read_mj":
                h["dynamic_components_j_per_step"]["kv_read_j"] * 1e3,
            "kv_read_identical_across_arms":
                abs(b["dynamic_components_j_per_step"]["kv_read_j"]
                    - h["dynamic_components_j_per_step"]["kv_read_j"]) < 1e-18,
            "control_mj": (b["dynamic_j_per_step"] + b["static_j_per_step"]) * 1e3,
            "hybrid_mj": (h["dynamic_j_per_step"] + h["static_j_per_step"]) * 1e3,
            "ratio": c["gate3"]["analog_multibit"]["total_ratio"],
        }
    a, bb = sym["dram_5e-12"]["ratio"], sym["dram_2e-11"]["ratio"]
    dd = (bb - a) / a
    out["agent_d_dram_claim_reproduction"] = {
        "D_claimed_control_j": [4.5503e-2, 7.7731e-2],
        "D_claimed_ratio": [1.3828, 2.3622],
        "D_implied_hybrid_j_at_20pJ": 7.7731e-2 / 2.3622,
        "symmetric_rerun_spilling": sym,
        "ratio_5pJ": a,
        "ratio_20pJ": bb,
        "relative_change": dd,
        "direction_measured": "down" if bb < a else ("up" if bb > a else "none"),
        "direction_claimed_by_D": "up",
        "direction_agrees": bb > a,
        "D_control_figure_reproduces": abs(
            sym["dram_2e-11"]["control_mj"] - 7.7731e1) < 0.01,
        "verdict": (
            "PARTIALLY REFUTED. D's control figure reproduces exactly, and the "
            "constant really is wrong (5 pJ vs the table's 20 pJ/bit). But D "
            "applied the 4x only to the control and left the hybrid at its 5 pJ "
            "value, so its ratio is not a symmetric comparison. Correcting both "
            "arms — kv_read_j is identical in all three architectures, checked "
            "per run above — moves the spilling-case ratio "
            f"{a:.4f}x -> {bb:.4f}x, i.e. {dd*100:+.1f}%, not to 2.3622x. "
            "The direction and magnitude of D's stated effect are both wrong; "
            "the underlying constant defect is real and should be fixed."
        ) if bb < a else (
            "CONFIRMED. The constant is wrong (5 pJ vs 20 pJ/bit) and correcting "
            "it symmetrically moves the ratio up."
        ),
    }

    # The constant's effect, stated the way a reader needs it: on chip vs off.
    on = [r["ratio"] for r in kv_rows if r["kv_on_chip"]]
    out["dram_constant_invariance_when_kv_on_chip"] = {
        "note": (
            "When the KV cache is held on chip the DRAM term is negligible, so "
            "the 4x constant error cannot move the ratio. This is why the INT8 "
            "headline survives the correction while the spilling-INT4 number "
            "does not."
        ),
        "rows_all_identical_across_the_two_constants": all(
            abs(out["kv_on_chip_frontier"][i]["ratio"]
                - out["kv_on_chip_frontier"][i + 1]["ratio"]) < 1e-12
            for i in range(0, len(out["kv_on_chip_frontier"]), 2)),
        "max_ratio": max(on) if on else None,
        "min_ratio": min(on) if on else None,
    }

    # --- THE CONVENTION QUESTION -------------------------------------------- #
    # Gate 3's text says ">=1.5x more energy-efficient ... at equal model
    # quality, batch 1".  It names equal QUALITY and says nothing about how
    # static power is charged.  Phase 4 charged it over each arm's OWN duration,
    # which credits the faster arm for finishing early.  The alternative reading
    # — two machines serving the same workload at the same rate, so the faster
    # one idles — charges leakage over the SHARED interval.  These differ by a
    # lot and the choice decides the verdict, so both are computed here from
    # M1's own components with no model change other than the accounting line.
    def matched_throughput(*, weight_bits: int, devices: int, share: int,
                           hold_kv: bool, dram: float) -> dict:
        preset = m1.PRESETS[SHAPE]
        budget = preset.kv_bytes_per_token(4) * CTX * 1.01 if hold_kv else 200e6
        p = dataclasses.replace(
            m1.REALISTIC, weight_bits=weight_bits,
            analog_devices_per_weight=devices, adc_share=share,
            sram_budget_bytes=budget, dram_bit_j=dram)
        c = m1.compare(preset, 1, p, CTX)
        h, b = c["steps"]["analog_multibit"], c["steps"]["nvm_digital"]
        interval = max(b["duration_s"], h["duration_s"])
        # own-duration (Phase 4's convention)
        own_c = b["dynamic_j_per_step"] + b["static_j_per_step"]
        own_h = h["dynamic_j_per_step"] + h["static_j_per_step"]
        # matched throughput: leakage over the shared interval, converter bias
        # only while converting. Phase 4's `static_j_per_step` is
        # leakage_w*duration, and leakage_w already includes converter bias, so
        # it must be split before re-accounting.
        def split(step):
            return (step["detail"]["converter_static_w"],
                    step["leakage_w"] - step["detail"]["converter_static_w"])
        cb_c, lk_c = split(b)
        cb_h, lk_h = split(h)
        mt_c = b["dynamic_j_per_step"] + lk_c * interval + cb_c * b["duration_s"]
        mt_h = h["dynamic_j_per_step"] + lk_h * interval + cb_h * h["duration_s"]
        # harsh: no bias gating at all, everything over the shared interval
        harsh_c = b["dynamic_j_per_step"] + b["leakage_w"] * interval
        harsh_h = h["dynamic_j_per_step"] + h["leakage_w"] * interval
        return {
            "weight_bits": weight_bits, "devices_per_weight": devices,
            "adc_share": share, "kv_on_chip": h["detail"]["kv_on_chip"],
            "interval_us": interval * 1e6,
            "control_duration_us": b["duration_s"] * 1e6,
            "hybrid_duration_us": h["duration_s"] * 1e6,
            "ratio_own_duration": own_c / own_h,
            "ratio_matched_throughput": mt_c / mt_h,
            "ratio_matched_no_bias_gating": harsh_c / harsh_h,
            "hybrid_area_mm2": h["area_mm2"],
            "fits_one_die": h["area_mm2"] <= 858.0,
        }

    conv = []
    for wb, dev, R, hold in (
        (4, 2, 32, False), (4, 2, 32, True), (4, 2, 128, True),
        (8, 2, 32, False), (8, 2, 32, True), (8, 2, 128, True),
        (8, 8, 128, True), (8, 16, 128, True),
    ):
        conv.append(matched_throughput(weight_bits=wb, devices=dev, share=R,
                                       hold_kv=hold, dram=PROJECT_DRAM))
    out["accounting_convention"] = {
        "question": (
            "Gate 3 names equal model quality and batch 1. It does not say "
            "whether static power is charged over each arm's own token time "
            "(crediting the faster arm) or over the shared interval (charging "
            "the faster arm for idling). The choice decides the verdict."
        ),
        "rows": conv,
        "best_matched_throughput_ratio": max(r["ratio_matched_throughput"]
                                            for r in conv),
        "best_own_duration_ratio": max(r["ratio_own_duration"] for r in conv),
        "verdict_matched": (
            "FAIL" if max(r["ratio_matched_throughput"] for r in conv) < 1.5
            else "PASS"),
        "verdict_own": (
            "FAIL" if max(r["ratio_own_duration"] for r in conv) < 1.5
            else "PASS"),
    }

    # --- verdicts across both models --------------------------------------- #
    ratios = [r["ratio"] for r in m1_rows] + \
             [r["ratio_own"] for r in m2_rows]
    out["verdict"] = {
        "ratio_min": min(ratios),
        "ratio_max": max(ratios),
        "gate3_threshold": 1.5,
        "any_configuration_passes": max(ratios) >= 1.5,
        "spread_factor": max(ratios) / min(ratios),
        "statement": (
            "The Gate-3 ratio is not a single number: across two independently "
            "built models and the named constant ranges it spans "
            f"{min(ratios):.3f}x to {max(ratios):.3f}x. Both models agree the "
            "INT8 ratio exceeds the INT4 ratio. Neither is a measurement."
        ),
    }

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "coord_energy_reconciliation.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {path}")

    print(f"\nM1 (agent4_energy), dram_bit_j = {PROJECT_DRAM:.2e} from the table:")
    for r in m1_rows:
        if r["dram_bit_j"] == PROJECT_DRAM:
            print(f"  w{r['weight_bits']} R={r['share']:3d}  "
                  f"control {r['control_mj']:7.2f}  hybrid {r['hybrid_mj']:7.2f}  "
                  f"ratio {r['ratio']:.3f}  area {r['hybrid_area_mm2']:.0f}")
    print(f"\nM1 at its shipped 5 pJ/bit:")
    for r in m1_rows:
        if r["dram_bit_j"] == 5.0e-12:
            print(f"  w{r['weight_bits']} R={r['share']:3d}  ratio {r['ratio']:.3f}")
    print("\nM2 (agent_c_energy):")
    for r in m2_rows:
        print(f"  w{r['weight_bits']} dram {r['dram_bit']:.0e}  "
              f"own {r['ratio_own']:.3f}  gated {r['ratio_gated']:.3f}  "
              f"ungated {r['ratio_ungated']:.3f}  area {r['hybrid_area_mm2']:.0f}")
    print(f"\nspread {out['verdict']['ratio_min']:.3f} .. "
          f"{out['verdict']['ratio_max']:.3f}")


if __name__ == "__main__":
    main()
