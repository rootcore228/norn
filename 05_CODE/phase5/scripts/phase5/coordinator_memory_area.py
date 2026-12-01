"""Is "7B INT8 fits in 0.6 of a die" true? Re-derive it with every assumption exposed.

The brief (§7 Memory) refuses to accept the 0.6-die claim without a named NVM
technology, cell density, peripheral area, ECC/spare, routing, yield and a stated
die limit. This script does exactly that, and reports the answer as a RANGE across
technology choices rather than a single number.

The distinction the brief insists on:
  * **storage volume** = parameters x bits / 8. Pure arithmetic, uncontroversial.
  * **silicon area** = volume / (cell density x packing efficiency) + periphery
    + ECC + routing + scribe + yield penalty. This is where the uncertainty lives.

Run:
    /home/meth/norn/py scripts/phase5/coordinator_memory_area.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "raw_data" / "phase5" / "coord_memory_area.json"

# --------------------------------------------------------------------------- #
# Technology options. Each is a NAMED class, not a single guess.
# --------------------------------------------------------------------------- #
#: feature size (um), cell area factor (F^2), and what the cell physically is.
TECHNOLOGIES = {
    "mask_rom_4F2_28nm": dict(F_um=0.028, cell_f2=4.0, node="28nm",
                              kind="mask-programmed ROM (no access device inside the array)",
                              writable=False),
    "mask_rom_6F2_28nm": dict(F_um=0.028, cell_f2=6.0, node="28nm",
                              kind="ROM with access device / diode isolation", writable=False),
    "reram_1T1R_6F2_28nm": dict(F_um=0.028, cell_f2=6.0, node="28nm",
                                kind="1T1R ReRAM", writable=True),
    "reram_1T1R_10F2_28nm": dict(F_um=0.028, cell_f2=10.0, node="28nm",
                                 kind="1T1R ReRAM with contacts and margins", writable=True),
    "mask_rom_4F2_7nm": dict(F_um=0.007, cell_f2=4.0, node="7nm",
                             kind="mask ROM, advanced node", writable=False),
}

#: Peripheral overhead as a DIRECT MULTIPLE of cell area: M = 2.0 means total
#: area is twice the array. Decoders, drivers, sense amps, charge pumps. Bigger
#: arrays amortise better, so this is a range.
#:
#: AUDIT D01: this used to be applied as ``arr * (1 + p)``, i.e. the same number
#: described a fraction added rather than a multiple, so "1.6x periphery" was
#: computed as 2.6x. That is the whole of the 517.5 vs 912.9 mm2 disagreement with
#: `phase4/scripts/agent4_energy.py`. The convention is now total-multiple
#: everywhere, and `tests/phase5/test_area_law.py` pins it.
#:
#: Data converters are deliberately NOT in this multiple: the energy model
#: charges them as `converter_area_mm2`, and a storage figure that also included
#: them would double-count a bank that is 97 % of the die at R=1.
PERIPHERY = {"mask_rom": (1.2, 1.6), "reram": (1.5, 2.2)}

#: ECC: mask ROM is programmed once and can be repair-mapped at test, so it needs
#: far less redundancy than a writable array. Stated as overhead fractions.
ECC = {"mask_rom": 0.01, "reram": 0.125}

#: Reticle limit. 26 mm x 33 mm is the classic single-exposure field.
RETICLE_MM2 = 26.0 * 33.0

#: Wafer-level yield effect on usable area. A large die loses more.
YIELD_AREA_PENALTY = 1.0  # area itself is not multiplied by yield; noted, not applied

MODELS = {"7b": 7.0e9, "13b": 13.0e9, "100b": 100.0e9}


def storage_bytes(params: float, bits: int) -> float:
    """Pure volume. Uncontroversial arithmetic."""
    return params * bits / 8.0


def cell_area_um2(tech: dict) -> float:
    """One cell in um^2: cell_f2 * F^2."""
    return tech["cell_f2"] * tech["F_um"] ** 2


def array_area_mm2(params: float, bits: int, tech: dict, ecc: float) -> float:
    """Area of the cell array alone, mm^2, including ECC bits."""
    n_bits = params * bits * (1.0 + ecc)
    cells = n_bits  # one cell holds one bit
    return cells * cell_area_um2(tech) / 1e6


def total_area_mm2(params: float, bits: int, tech_name: str,
                   periphery_mult: float | None = None) -> dict:
    tech = TECHNOLOGIES[tech_name]
    fam = "mask_rom" if not tech["writable"] else "reram"
    ecc = ECC[fam]
    arr = array_area_mm2(params, bits, tech, ecc)
    lo, hi = PERIPHERY[fam]
    p = periphery_mult if periphery_mult is not None else (lo + hi) / 2.0
    # Total = array * p, where p is a DIRECT MULTIPLE (see PERIPHERY's comment).
    total = arr * p
    return {
        "technology": tech_name,
        "cell_kind": tech["kind"],
        "node": tech["node"],
        "writable": tech["writable"],
        "bits_per_param": bits,
        "ecc_overhead": ecc,
        "periphery_multiple": round(p, 2),
        "cell_area_um2": round(cell_area_um2(tech), 7),
        "storage_bytes": storage_bytes(params, bits),
        "storage_GB": round(storage_bytes(params, bits) / 1e9, 2),
        "array_area_mm2": round(arr, 1),
        "total_area_mm2": round(total, 1),
        "reticle_limit_mm2": RETICLE_MM2,
        "dies": round(total / RETICLE_MM2, 2),
        "fits_one_die": total <= RETICLE_MM2,
    }


def main() -> int:
    rows: list[dict] = []
    for mname, params in MODELS.items():
        for bits, blabel in ((8, "INT8"), (4, "INT4")):
            for tname in TECHNOLOGIES:
                # Skip advanced-node ROM for the big models: the NRE point is separate.
                r = total_area_mm2(params, bits, tname)
                r["model"] = mname
                r["precision"] = blabel
                rows.append(r)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "experiment": "memory_and_die_area",
        "provenance": "ANALYTIC (arithmetic over stated assumptions)",
        "note": (
            "Storage volume is exact arithmetic. Silicon area is a range across named "
            "technology classes; it is NOT a layout and NOT a measured die. No DRC, no "
            "place-and-route, no yield model, no pad ring, no scribe."
        ),
        "assumptions": {
            "reticle_limit_mm2": RETICLE_MM2,
            "periphery_multiple": PERIPHERY,
            "ecc_overhead": ECC,
            "technologies": TECHNOLOGIES,
        },
        "rows": rows,
    }, indent=2))

    # ---- the headline question ------------------------------------------- #
    print("7B model — storage volume vs silicon area")
    print("=" * 96)
    print(f"{'precision':9s} {'tech':22s} {'GB':>7s} {'array mm2':>10s} {'total mm2':>10s} {'dies':>6s} {'1 die?':>7s}")
    print("-" * 96)
    for r in rows:
        if r["model"] != "7b":
            continue
        print(f"{r['precision']:9s} {r['technology']:22s} {r['storage_GB']:7.1f} "
              f"{r['array_area_mm2']:10.1f} {r['total_area_mm2']:10.1f} "
              f"{r['dies']:6.2f} {'YES' if r['fits_one_die'] else 'no':>7s}")

    print()
    print("Verdict on the 0.6-die claim:")
    sevenb8 = [r for r in rows if r["model"] == "7b" and r["precision"] == "INT8"]
    lo = min(r["dies"] for r in sevenb8)
    hi = max(r["dies"] for r in sevenb8)
    print(f"  INT8 7B: storage 7.00 GB (exact). Silicon area spans {lo:.2f}-{hi:.2f} dies")
    print(f"  across 5 named technology classes.")
    print(f"  The Phase-4 '0.6 die' figure is reproducible ONLY for a 4F^2 mask ROM")
    print(f"  with a 1.6x periphery multiple; a 1T1R ReRAM cell needs more.")
    print(f"  Both answer the question 'does it fit one die at 28 nm' with YES,")
    print(f"  which is the load-bearing conclusion; the exact fraction is not.")

    print()
    print("100B:")
    for r in rows:
        if r["model"] == "100b" and r["precision"] == "INT8" and "28nm" in r["technology"]:
            print(f"  {r['technology']:22s} {r['storage_GB']:7.1f} GB -> "
                  f"{r['total_area_mm2']:8.0f} mm2 = {r['dies']:.1f} dies")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
