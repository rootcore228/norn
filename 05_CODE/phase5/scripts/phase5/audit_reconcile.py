"""Agent D — component-by-component reconciliation against Phase-4's artifact.

This is the "different method" check: my `audit_energy_chain.step()` shares no
code with `agent4_energy`.  If every component lands within 1e-9 relative, the
Phase-4 model is reproduced and any coordinator error is downstream of it.

Run:  /home/meth/norn/py scripts/phase5/audit_reconcile.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_energy_chain as A

PHASE5 = Path(__file__).resolve().parents[2]
PHASE4 = PHASE5.parent / "phase4"
OUT = PHASE5 / "raw_data" / "phase5" / "d_reconcile.json"

A4 = json.loads((PHASE4 / "raw_data" / "a4_energy.json").read_text())

# component name in my model -> key in the artifact's dynamic_components_j_per_step
ALIAS = {
    "weight_read_j": "weight_read_j",
    "crossbar_j": "crossbar_j",
    "dac_j": "dac_j",
    "adc_j": "adc_j",
    "tia_j": "tia_j",
    "digital_mac_j": "digital_mac_j",
    "accumulate_j": "accumulate_j",
    "sram_j": "sram_j",
    "kv_read_j": "kv_read_j",
    "kv_write_j": "kv_write_j",
    "controller_j": "controller_j",
    "interconnect_j": "interconnect_j",
    "extension_memory_j": "extension_memory_j",
}


def main() -> int:
    ekw = A.e_cell_from_artifact(
        next(r for r in A4["sweep"] if r["model"] == "llama-7b" and r["batch"] == 1))
    t_settle = 2.2 * (512 * A.R_WIRE_COL_OHM) * (512 * A.C_DEVICE_F)

    results = []
    worst = 0.0
    for row in A4["sweep"]:
        if row["model"] != "llama-7b" or row["batch"] != 1:
            continue
        ctx = row["ctx"]
        for art_arch, table in (("nvm_digital", "digital"),
                                ("analog_multibit", "multibit"),
                                ("analog_bitserial", "bitserial")):
            art = row["steps"][art_arch]
            mine = A.step(table=table, bits=4, ctx=ctx, ekw=ekw, t_settle=t_settle)
            ac = art["dynamic_components_j_per_step"]
            mism = {}
            for mine_k, art_k in ALIAS.items():
                mv, av = mine["components"].get(mine_k, 0.0), ac.get(art_k, 0.0)
                den = max(abs(av), 1e-15)
                rel = abs(mv - av) / den
                if rel > 1e-9:
                    mism[art_k] = {"mine": mv, "artifact": av, "rel": rel}
                    worst = max(worst, rel)
            checks = {
                "dynamic_j": (mine["dynamic_j"], art["dynamic_j_per_step"]),
                "static_j": (mine["static_j"], art["static_j_per_step"]),
                "total_j": (mine["total_j"], art["total_j_per_step"]),
                "leakage_w": (mine["leakage_w"], art["leakage_w"]),
                "area_mm2": (mine["area_mm2"], art["area_mm2"]),
                "duration_s": (mine["duration_s"], art["duration_s"]),
                "n_converters": (float(mine["n_converters"]), float(art["n_converters"])),
                "n_tiles": (float(mine["n_tiles"]), float(art["n_tiles"])),
            }
            bad = {k: {"mine": v[0], "artifact": v[1],
                       "rel": abs(v[0] - v[1]) / max(abs(v[1]), 1e-15)}
                   for k, v in checks.items()
                   if abs(v[0] - v[1]) / max(abs(v[1]), 1e-15) > 1e-9}
            results.append({
                "ctx": ctx, "arch": art_arch,
                "component_mismatches": mism,
                "aggregate_mismatches": bad,
                "clean": not mism and not bad,
            })

    n = len(results)
    clean = sum(1 for r in results if r["clean"])
    print(f"reconciled {clean}/{n} (model, batch, ctx, arch) cells exactly")
    for r in results:
        if not r["clean"]:
            print(" MISMATCH ctx", r["ctx"], r["arch"])
            for k, v in r["component_mismatches"].items():
                print(f"   comp {k}: mine {v['mine']:.6g} artifact {v['artifact']:.6g} "
                      f"rel {v['rel']:.2e}")
            for k, v in r["aggregate_mismatches"].items():
                print(f"   agg  {k}: mine {v['mine']:.6g} artifact {v['artifact']:.6g} "
                      f"rel {v['rel']:.2e}")
    print(f"worst relative component error: {worst:.3e}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "experiment": "agent_d_reconciliation",
        "provenance": "ARITHMETIC over ESTIMATED/ASSUMED constants",
        "method": "independent re-implementation of agent4_energy.evaluate()",
        "cells_checked": n,
        "cells_exact": clean,
        "worst_component_rel_error": worst,
        "results": results,
    }, indent=2))
    print(f"wrote {OUT}")
    return 0 if clean == n else 1


if __name__ == "__main__":
    raise SystemExit(main())
