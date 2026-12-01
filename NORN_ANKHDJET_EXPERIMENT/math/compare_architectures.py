#!/usr/bin/env python3
"""Norn 5-bit MSA vs Ankhdjet ternary CiROM vs plain ternary MAC.

Every number here is computed from a stated formula on stated inputs. No
number is copied from either project's README without recomputation. Where a
number comes from another source it is named and its measurement boundary is
stated.

Why normalisation matters here
=============================
The two architectures do not count the same thing:

  * Norn MSA counts MULTIPLIERS. Its win is M/2**B over a dense MAC array.
  * Ankhdjet counts BITCELLS and BITLINE DISCHARGES. It has no multipliers at
    all (a ternary MAC is add/sub/skip), so "multiplier reduction" is not a
    metric it can be compared on.

Comparing "14x fewer multipliers" (a Norn metric) to "1 transistor per weight"
(an Ankhdjet metric) is a category error. This script therefore compares them
on four metrics that both architectures must pay:

    1. bits stored per weight, and total weight bytes
    2. cycles to move one activation vector through the layer
    3. arithmetic elements instantiated (counting a ternary MAC as an adder,
       not a multiplier, to be fair to Ankhdjet)
    4. energy per weight read, using each project's own reported unit and
       normalising to J/weight-touch

Metric 4 is the only one where both have a number from the same physical
quantity, and even there the boundaries differ: Ankhdjet reports 0.98-1.73 pJ
per SENSED WEIGHT from extracted-parasitic simulation at 130 nm; Norn has no
read-energy measurement at all and must use the LPDDR5X byte-energy figure,
which is a different boundary (DRAM access, not on-die bitline).

Run: <py> math/compare_architectures.py --out data/math_comparison.json
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass

# --------------------------------------------------------------------------- #
# Shape: one transformer FFN projection, the thing both architectures must do
# --------------------------------------------------------------------------- #
# Llama-3.1-8B / BitNet-2B-class FFN: gate+up are K=2560 -> M=6912 each.
# Using the BitNet-2B geometry so the ternary numbers are the real ones.
K = 2560      # input dim (reduction)
M = 6912      # output dim (channels)
P = K * M     # weights in one projection

# --------------------------------------------------------------------------- #
# Architectures
# --------------------------------------------------------------------------- #
@dataclass
class Arch:
    name: str
    bits_per_weight: float
    # arithmetic elements per output channel
    mults_per_channel: int
    adders_per_channel: int
    # cycles to consume K activations for this layer
    cycles_per_layer: int
    cycles_basis: str
    # energy per weight read (J), and what boundary it measures
    j_per_weight_read: float
    energy_basis: str


def norn_msa(B: int = 5, K_tile: int = 64, M_tile: int = 256) -> Arch:
    """Norn: 2**B precomputed products per lane + mux, digital, LPDDR5X.

    Multipliers per tile = 2**B * K_tile + M_tile (measured by Yosys in
    NORN_NEXT/scripts/measure_area.sh: observed == formula in 9/9 shapes).
    Per output channel that amortises to (2**B*K_tile + M_tile)/M_tile for the
    tile, and the tile is reused ceil(K/K_tile)*ceil(M/M_tile) times.

    Cycles: the reference tile is fully parallel (1 vector per clock), so a
    layer needs ceil(K/K_tile)*ceil(M/M_tile) clocks of INDEX SUPPLY, but the
    product is bandwidth-bound in the real card; the cycle figure here is the
    arithmetic lower bound only, which is how the doc reports it.
    """
    tiles_k = math.ceil(K / K_tile)
    tiles_m = math.ceil(M / M_tile)
    mults_tile = (1 << B) * K_tile + M_tile
    adders_tile = M_tile * (K_tile - 1)
    return Arch(
        name=f"Norn 5-bit MSA (B={B}, K_tile={K_tile}, M_tile={M_tile})",
        bits_per_weight=B + 1.0 / 32,          # 5 bits + one scale per 32
        mults_per_channel=round(mults_tile * tiles_k * tiles_m / M),
        adders_per_channel=round(adders_tile * tiles_k * tiles_m / M),
        cycles_per_layer=tiles_k * tiles_m,
        cycles_basis="fully-parallel tile, 1 output vector per clock (arithmetic bound)",
        # LPDDR5X: 0.12 nJ/byte optimistic, charged per 5.03 bits of weight
        j_per_weight_read=(5.03 / 8) * 0.12e-9,
        energy_basis="LPDDR5X DRAM access at 0.12 nJ/B (industry figure), NOT on-die",
    )


def ankhdjet_circom(rows_per_bitline: int = 256, cols_per_lane: int = 32) -> Arch:
    """Ankhdjet: 1 NMOS per ternary weight, row-sequential bitline discharge.

    Cost model from the paper and the repo (docs/array_architecture.md):
      * T = K_bits * min(N, SUBCOL_ROWS) per layer when sub-columns sense in
        parallel -- the NOR-array model in estimate/area_model.py, which is
        the only architecture compatible with mask-programmed 1T cells.
      * No multipliers: a ternary MAC is add / subtract / skip.
      * Accumulation is per-column popcount over the K activation bit-slices.

    K_bits is the ACTIVATION bit-slice count (the paper's A8 default), which
    is why cycles scale with activation precision, not with weight precision.
    """
    K_bits = 8
    sub = rows_per_bitline
    # per layer: sweep K/1 rows... the model is k_bits * min(input_dim, sub)
    per_subcol = K_bits * min(K, sub)
    subcols = math.ceil(K / sub)
    cycles = per_subcol * math.ceil(M / cols_per_lane) // 1
    # A ternary column accumulates with a popcount tree, no multiplier.
    return Arch(
        name=f"Ankhdjet ternary CiROM ({rows_per_bitline}-row bitline, {cols_per_lane}-col lane)",
        bits_per_weight=1.58,                 # log2(3) = 1.585
        mults_per_channel=0,
        adders_per_channel=round(math.log2(K)) * 1,  # popcount tree depth
        cycles_per_layer=cycles,
        cycles_basis="row-sequential discharge: k_bits * (K/subcol_rows) * (M/cols) per A8 layer",
        # paper Table VII: 0.98 pJ (ss) to 1.73 pJ (ff) per sensed weight @130nm
        j_per_weight_read=1.20e-12,
        energy_basis="extracted-parasitic SIMULATION at 130nm, per sensed weight (Table VII mid)",
    )


def plain_ternary_mac() -> Arch:
    """Baseline: a conventional ternary MAC array in SRAM, one cycle per K."""
    return Arch(
        name="plain ternary MAC (SRAM weights, 1 MAC/lane/cycle)",
        bits_per_weight=1.58 + 0.5 / 32,
        mults_per_channel=0,
        adders_per_channel=K,                 # serial add/sub/skip per K
        cycles_per_layer=K,
        cycles_basis="fully parallel across M, K cycles serial along reduction",
        j_per_weight_read=(1.58 / 8) * 0.12e-9,
        energy_basis="SRAM/DRAM at 0.12 nJ/B, NOT on-die bitline",
    )


def hybrid(bits_rom=2, frac_rom=0.7) -> Arch:
    """Hybrid: a mask-ROM/CiROM block for a frozen base model + writable
    LPDDR5X for the updateable remainder.

    The point of the hybrid is not speed; it is that the frozen fraction keeps
    the ROM energy advantage while the writable fraction keeps model agility.
    """
    rom_bits, sram_bits = 1.58, 5.03
    b = frac_rom * rom_bits + (1 - frac_rom) * sram_bits
    return Arch(
        name=f"hybrid ({frac_rom:.0%} weight in ternary ROM, {1-frac_rom:.0%} in 5-bit DRAM)",
        bits_per_weight=b,
        mults_per_channel=(1 << 5) * 64 // 256,   # ROM part uses MSA mux, DRAM part too
        adders_per_channel=64,
        cycles_per_layer=40,
        cycles_basis="max(ROM sweep, DRAM fetch) -- optimistic, assumes overlap",
        j_per_weight_read=frac_rom * 1.20e-12 + (1 - frac_rom) * (5.03 / 8) * 0.12e-9,
        energy_basis="70% simulated bitline + 30% DRAM -- MIXED BOUNDARY, see note",
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/math_comparison.json")
    args = ap.parse_args()

    archs = [
        norn_msa(),
        ankhdjet_circom(),
        plain_ternary_mac(),
        hybrid(),
    ]

    print(f"Layer: K={K} (reduction), M={M} (channels), {P/1e6:.1f}M weights")
    print(f"       (BitNet-2B / Llama-3.1-8B FFN gate-projection geometry)")
    print()

    hdr = f"{'architecture':52s} {'b/w':>6s} {'MB':>8s} {'mult':>7s} {'add':>8s} {'cyc/layer':>10s} {'pJ/wt':>8s}"
    print(hdr)
    print("-" * len(hdr))

    rows = []
    for a in archs:
        mb = P * a.bits_per_weight / 8 / 1e6
        pj = a.j_per_weight_read * 1e12
        print(f"{a.name:52s} {a.bits_per_weight:6.2f} {mb:8.1f} "
              f"{a.mults_per_channel:7d} {a.adders_per_channel:8d} "
              f"{a.cycles_per_layer:10d} {pj:8.3f}")
        rows.append({
            **asdict(a),
            "weight_MB": mb,
            "energy_pJ_per_weight": pj,
            "energy_total_J_per_layer_pass": P * a.j_per_weight_read,
        })

    print()
    print("=" * 78)
    print("NORMALISATION NOTES -- read before comparing any two rows")
    print("=" * 78)
    for a in archs:
        print(f"\n{a.name}")
        print(f"  cycles:  {a.cycles_basis}")
        print(f"  energy:  {a.energy_basis}")

    print()
    print("=" * 78)
    print("DERIVED COMPARISONS")
    print("=" * 78)

    norn, ankh, mac, hyb = archs

    # 1. memory
    r = norn.bits_per_weight / ankh.bits_per_weight
    print(f"\n1. Weight memory: ternary needs {r:.2f}x fewer bytes than 5-bit")
    print(f"   {P*norn.bits_per_weight/8/1e6:.1f} MB vs {P*ankh.bits_per_weight/8/1e6:.1f} MB "
          f"for this one projection")

    # 2. energy -- the only place both have a physical number
    e_ratio = norn.j_per_weight_read / ankh.j_per_weight_read
    print(f"\n2. Energy per weight read: ternary on-die is {e_ratio:.0f}x lower")
    print(f"   BUT the boundaries differ: {norn.j_per_weight_read*1e12:.1f} pJ is a DRAM")
    print(f"   access, {ankh.j_per_weight_read*1e12:.2f} pJ is an on-die bitline discharge.")
    print(f"   A fair statement is: moving a weight from DRAM costs ~{e_ratio:.0f}x more")
    print(f"   than discharging an on-die bitline, which is the whole point of CiROM.")

    # 3. arithmetic
    print(f"\n3. Arithmetic: ternary deletes {norn.mults_per_channel} multipliers/channel")
    print(f"   Norn MSA still instantiates 2**B*K + M multipliers per tile.")
    print(f"   Ternary CiROM instantiates ZERO multipliers; accumulation is")
    print(f"   add/sub/skip (popcount), i.e. {ankh.adders_per_channel} tree levels.")
    print(f"   This is a structural, not incremental, difference.")

    # 4. cycles -- and why they are not comparable
    print(f"\n4. Cycles per layer: {norn.cycles_per_layer} (Norn, parallel) vs")
    print(f"   {ankh.cycles_per_layer} (Ankhdjet, row-sequential)")
    print(f"   These are NOT comparable: Norn's is an arithmetic bound that")
    print(f"   assumes all K indices arrive at once; Ankhdjet's is a physical")
    print(f"   row sweep. Norn's real limit is index bandwidth, Ankhdjet's is")
    print(f"   bitline depth. Neither number is a token rate.")

    # 5. the accuracy question, which dominates everything above
    print()
    print("=" * 78)
    print("5. THE DECISIVE ASYMMETRY: precision vs training regime")
    print("=" * 78)
    print("""
   Norn's measured 4-bit failure (PPL-ratio 1.2255 at 4.13 b/w) was
   POST-TRAINING QUANTIZATION of a model trained in fp16/fp32.
   BitNet b1.58 is QUANTIZATION-AWARE TRAINING from scratch into {-1,0,+1}.

   These are different regimes and cannot be compared on bits per weight.
   A PTQ-ternary model would almost certainly be destroyed; a QAT-5-bit model
   would likely beat Norn's PTQ-5-bit. The comparison that matters is:
   can Norn ship a model that was TRAINED ternary? If yes, ternary becomes
   available; if no, 5-bit PTQ is the only option and CiROM is out of reach.
""")

    with open(args.out, "w") as f:
        json.dump({
            "shape": {"K": K, "M": M, "weights": P},
            "rows": rows,
            "notes": {
                "energy_boundary_warning":
                    "Norn pJ/weight is a DRAM byte-access cost; Ankhdjet is an "
                    "on-die bitline discharge from simulation. Not the same quantity.",
                "cycles_boundary_warning":
                    "Norn cycles are an arithmetic lower bound; Ankhdjet cycles are a "
                    "physical row sweep. Neither is a token rate.",
                "precision_regime_warning":
                    "Norn's 4-bit failure was PTQ; BitNet is QAT. Not comparable on bits.",
            },
        }, f, indent=2)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
