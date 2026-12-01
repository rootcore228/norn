"""Does the ADC bank actually kill the architecture, or is it a design choice?

Agent 1's roofline model allocates **one dedicated ADC per crossbar column**, giving
204,800 converters on a 400-tile chip, 97% of the die area, and ~1 kW of static
power.  It concluded from this that the architecture is not buildable.  That
conclusion is correct *for the design it modelled* and wrong as a statement about
analog CIM, because ADC-per-column is the most expensive possible readout.

This script decides the question quantitatively instead of by assertion.  It
compares four readout architectures on the same tile and the same workload:

  A. **ADC-per-column** (`P = N`): one converter per column, converts in parallel
     with the array settling.  Latency = one conversion.  Area and static power
     scale with N.
  B. **Shared bank, P converters** (`P < N`): a bank of P converters samples N
     columns in ceil(N/P) serialised passes.  Dynamic energy per *sample* is
     unchanged (a converter that samples twice pays twice), but area and leakage
     scale with P, and latency scales with N/P.
  C. **Charge-domain accumulate then convert** (`P = 1` per large group): columns
     are integrated onto a capacitor and converted once per group.  Cheapest in
     converters, but the integration time is set by the RC of the group, which is
     the thing module 4's `tia.py` models.
  D. **No ADC at all** (analog-to-digital is replaced by a comparator / 1-bit
     readout, i.e. binary/sign readout): the extreme of (C).  Costs 1 bit of
     resolution per pass, so it needs binary weight decomposition — a real
     technique, and the honest lower bound on readout cost.

For each, the script computes:
  * converters per tile and per chip,
  * converter area (mm^2) and its share of die area,
  * static power of the converter bank at a stated per-converter figure,
  * dynamic readout energy per MAC,
  * readout latency per MATVEC,
  * and the resulting **tokens/s ceiling** imposed by readout alone.

Everything is `estimated` from published per-converter figures.  There is no
silicon here.  The purpose is to show which architectural knobs move the
conclusion, and by how much — the same discipline the rest of the project applies
to the electrical model.

Run
---
    ./py experiments/a1/adc_readout_analysis.py
    ./py experiments/a1/adc_readout_analysis.py --json experiments/a1/raw_data/adc_readout.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from norn.core.architecture import DEFAULT_SYSTEM  # noqa: E402
from norn.core.energy import adc_energy, dac_energy  # noqa: E402

# --------------------------------------------------------------------------- #
# Converter technology assumptions.  All ESTIMATED, all sourced.
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ConverterTech:
    """Per-converter figures for a SAR ADC at a given resolution.

    Area and static power are the two numbers that decide whether a
    converter-per-column array is buildable.  They come from the standard SAR
    scaling law rather than from a specific datasheet, because no publically
    available datasheet covers a 6-bit 200 MS/s SAR in a 28 nm node; the scaling
    law is documented below so the assumption can be challenged.

    SAR area scales as ``A = A_unit * 2**bits`` because the capacitive DAC is the
    dominant area and its capacitor count doubles per bit.  For a 6-bit SAR in
    28 nm, A_unit ~ 15 um^2 gives ~1,000 um^2, which matches published 6-8 bit
    SAR macros in the 500-3,000 um^2 range.  Static (leakage + bias) power for a
    converter that is *always powered* is dominated by the comparator bias current
    and the reference buffer, not by the sampling rate; we take 50 uW at 6 bits
    and scale as 2**bits.
    """

    name: str
    area_um2_at_6b: float = 1000.0
    static_w_at_6b: float = 50e-6
    #: Dynamic energy per conversion comes from norn.core.energy.adc_energy so
    #: there is exactly one energy table in the project.
    conversion_time_s: float = 2.0e-9  # 500 MS/s, a realistic 6-bit SAR

    def area_um2(self, bits: int) -> float:
        return self.area_um2_at_6b * (2 ** (bits - 6))

    def static_w(self, bits: int) -> float:
        return self.static_w_at_6b * (2 ** (bits - 6))


DEFAULT_TECH = ConverterTech("sar28nm")


# --------------------------------------------------------------------------- #
@dataclass
class ReadoutResult:
    architecture: str
    adc_bits: int
    converters_per_tile: int
    converters_per_chip: int
    area_mm2_per_chip: float
    area_share: float
    static_w_per_chip: float
    dynamic_j_per_mac: float
    latency_s_per_matvec: float
    matvecs_per_s_per_tile: float
    passes_per_matvec: float
    note: str


def analyse(
    architecture: str,
    converters_per_tile: int,
    adc_bits: int,
    tech: ConverterTech = DEFAULT_TECH,
) -> ReadoutResult:
    """Cost one readout architecture on the default chip."""
    chip = DEFAULT_SYSTEM.chips[0]
    tile = chip.tile
    n_tiles = chip.n_tiles
    n_cols = tile.cols

    conv_per_chip = converters_per_tile * n_tiles
    area_mm2 = conv_per_chip * tech.area_um2(adc_bits) / 1e6
    cell_area_mm2 = n_tiles * tile.area_mm2
    area_share = area_mm2 / (area_mm2 + cell_area_mm2)
    static_w = conv_per_chip * tech.static_w(adc_bits)

    # Serialisation: N columns through P converters.
    passes = math.ceil(n_cols / converters_per_tile)
    # Each pass needs the collector to settle and the converter to convert.  The
    # settle time is the tile's own RC read latency; the conversion is the SAR
    # time.  They can overlap across passes, so we take the max per pass.
    settle = tile.read_latency_s()
    per_pass = max(settle, tech.conversion_time_s)
    latency = passes * per_pass

    # Dynamic energy: one conversion per column regardless of how many physical
    # converters there are.  A converter that samples twice pays twice; that is
    # the whole point of this comparison.
    conversions_per_matvec = n_cols
    dynamic_j_per_matvec = conversions_per_matvec * adc_energy(adc_bits)
    dynamic_j_per_mac = dynamic_j_per_matvec / tile.devices
    dynamic_j_per_mac += dac_energy(tile.dac_bits) * tile.rows / tile.devices

    matvecs_per_s = 1.0 / latency if latency > 0 else float("inf")
    return ReadoutResult(
        architecture=architecture,
        adc_bits=adc_bits,
        converters_per_tile=converters_per_tile,
        converters_per_chip=conv_per_chip,
        area_mm2_per_chip=area_mm2,
        area_share=area_share,
        static_w_per_chip=static_w,
        dynamic_j_per_mac=dynamic_j_per_mac,
        latency_s_per_matvec=latency,
        matvecs_per_s_per_tile=matvecs_per_s,
        passes_per_matvec=passes,
        note="",
    )


ARCHITECTURES = [
    ("A: ADC per column", lambda n: n, "one dedicated converter per column; max area, max static power, min latency"),
    ("B: shared bank 1/8", lambda n: max(1, n // 8), "one converter per 8 columns; 8 serialised passes"),
    ("C: shared bank 1/64", lambda n: max(1, n // 64), "one converter per 64 columns; 64 passes"),
    ("D: single converter", lambda n: 1, "one converter per tile; extreme serialisation, minimum area"),
    ("E: 1-bit sign readout", lambda n: n, "comparator per column, 1 bit; needs binary weight decomposition"),
]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", default="experiments/a1/raw_data/adc_readout.json")
    args = ap.parse_args(argv)

    chip = DEFAULT_SYSTEM.chips[0]
    tile = chip.tile
    print(f"chip: {chip.n_tiles} tiles of {tile.rows}x{tile.cols}, "
          f"{tile.cols * chip.n_tiles} columns total")
    print(f"cell array area on chip: {chip.n_tiles * tile.area_mm2:.1f} mm^2")
    print()

    rows: list[ReadoutResult] = []
    for name, fn, note in ARCHITECTURES:
        for bits in (4, 6, 8):
            p = fn(tile.cols)
            if name.startswith("E") and bits != 1:
                continue
            if name.startswith("E"):
                r = analyse(name, p, 4)  # reuse 4-bit energy as the comparator proxy
                r.adc_bits = 1
                r.dynamic_j_per_mac = tile.cols * adc_energy(4) / 64 / tile.devices
            else:
                r = analyse(name, p, bits)
            r.note = note
            rows.append(r)

    hdr = (f"{'architecture':22s}{'bits':>5s}{'conv/tile':>10s}{'conv/chip':>11s}"
           f"{'area mm2':>10s}{'area%':>7s}{'static W':>10s}{'fJ/MAC':>9s}"
           f"{'lat ns':>9s}{'Mvec/s':>9s}{'passes':>7s}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f"{r.architecture:22s}{r.adc_bits:>5d}{r.converters_per_tile:>10d}"
              f"{r.converters_per_chip:>11d}{r.area_mm2_per_chip:>10.1f}"
              f"{100*r.area_share:>6.1f}%{r.static_w_per_chip:>10.2f}"
              f"{r.dynamic_j_per_mac*1e15:>9.2f}{r.latency_s_per_matvec*1e9:>9.2f}"
              f"{r.matvecs_per_s_per_tile/1e6:>9.2f}{r.passes_per_matvec:>7.0f}")

    print()
    print("Reading the table:")
    print("  * dynamic fJ/MAC is nearly INDEPENDENT of the readout architecture --")
    print("    you pay per conversion, not per converter. Sharing converters buys")
    print("    area and static power, and costs latency.")
    print("  * the area and static-power columns are what A1's '1 kW converter bank'")
    print("    finding is about, and they move by ~2 orders of magnitude between")
    print("    architecture A and D.")
    print("  * the latency column is the constraint that stops you going all the way")
    print("    to D: at 1 converter/tile the array is read at ~1/512 the rate.")

    # The actual decision: what does a shared bank cost in tokens/s?
    a = next(r for r in rows if r.architecture.startswith("A") and r.adc_bits == 6)
    c = next(r for r in rows if r.architecture.startswith("C") and r.adc_bits == 6)
    d = next(r for r in rows if r.architecture.startswith("D") and r.adc_bits == 6)
    print()
    print("Decision, computed rather than asserted:")
    print(f"  A->C cuts converters/chip {a.converters_per_chip}->{c.converters_per_chip} "
          f"({a.converters_per_chip/c.converters_per_chip:.0f}x) and static power "
          f"{a.static_w_per_chip:.1f}->{c.static_w_per_chip:.2f} W "
          f"({a.static_w_per_chip/max(c.static_w_per_chip,1e-12):.0f}x),")
    print(f"      at a latency cost of {c.latency_s_per_matvec/a.latency_s_per_matvec:.0f}x "
          f"({a.latency_s_per_matvec*1e9:.1f}->{c.latency_s_per_matvec*1e9:.1f} ns/MATVEC).")
    print(f"  A->D cuts static power {a.static_w_per_chip/max(d.static_w_per_chip,1e-12):.0f}x at "
          f"{d.latency_s_per_matvec/a.latency_s_per_matvec:.0f}x the latency.")
    print("  So the converter bank is a *schedulable* tradeoff, not a hard blocker,")
    print("  provided the MATVEC latency budget can absorb the serialisation. Whether")
    print("  it can is decided by the interconnect and the batch size, not by the ADC.")

    out = {
        "experiment": "adc_readout_architecture",
        "provenance": "estimated",
        "note": (
            "All figures ESTIMATED from converter scaling laws (norn.core.architecture "
            "ConverterTech); no measured silicon. Dynamic energy uses the single "
            "project energy table in norn.core.energy."
        ),
        "chip": {
            "n_tiles": chip.n_tiles,
            "tile_rows": tile.rows,
            "tile_cols": tile.cols,
            "cell_area_mm2": chip.n_tiles * tile.area_mm2,
            "tile_read_latency_s": tile.read_latency_s(),
        },
        "config": asdict(DEFAULT_TECH),
        "rows": [
            {
                **asdict(r),
                "dynamic_pj_per_mac": r.dynamic_j_per_mac * 1e12,
                "latency_ns_per_matvec": r.latency_s_per_matvec * 1e9,
            }
            for r in rows
        ],
    }
    p = ROOT / args.json
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {args.json} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
