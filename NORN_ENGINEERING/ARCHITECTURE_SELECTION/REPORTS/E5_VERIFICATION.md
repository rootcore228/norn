# E5 — RTL Canonicalisation and Regression

**Date:** 2026-11-28. **L3** — Verilator 5.048 simulation.

---

## 1. Single canonical source tree

The RTL previously existed in two places (`NORN_NEXT/` original and
`NORN_NEXT_COPY/`). This phase establishes **one canonical tree for all
architecture work**:

```
ARCHITECTURE_SELECTION/RTL/MSA/     msa_pkg.sv, msa_tile.sv,
                                    msa_tile_grouped.sv, msa_param_check.sv
ARCHITECTURE_SELECTION/RTL/INT5_MAC/ int5_mac_tile.sv
```

All four MSA files are byte-identical copies of the working copy, which
already carries the three fixes from the Critical Validation phase. The
original `NORN_NEXT/` remains untouched (35 files, sha256 verified).

## 2. Regression: one binary per documented bug

`VERIFICATION/run_regression.sh` builds and runs two testbenches:

| bug | test | assertion | result |
|---|---|---|---|
| **B1** group saturation lost its overflow flag | `tb_b1_grouped.cpp` | `ovf_o == 1` when a group saturates and the sum fits | **PASS** |
| **B1** (value) | same | saturated value `== 524287` | **PASS** |
| **B3** saturation unreachable at K=32 | `tb_b34_tile.cpp` | at ACC_W=20/K=31, value `== 524287`, `ovf_o == 1` | **PASS** |
| **B4** reset clears codebook | same | after reset with no reload, output `== 0` | **PASS** |

```
REGRESSION: PASS
```

## 3. The regression is proven to detect a revert

A test that cannot fail is worthless. I mutated the fix:

```verilog
// RTL/MSA/msa_tile_grouped.sv line 236, MUTATED:
wire ovf_any = |ovf_sum;              // group flags dropped
// restored:
wire ovf_any = |ovf_sum | |ovf_grp_ch;
```

Result with the mutation:

```
=== B1: grouped overflow propagation ===
  FAIL B1 group saturates -> ovf_o        got 0 want 1
  ok   B1 saturated value saturates       = 524287
RESULT: FAIL (1 failures)
```

**The regression catches the reintroduction of B1.** RTL restored and verified
byte-identical afterwards.

## 4. Parameter validation

`msa_param_check.sv` is a loop-free module so a front end can reach its
`$error` (inside `msa_tile` the K-dependent generate loops unroll before the
generate-if is evaluated, which hides the message). Verified:

| shape | expected | observed |
|---|---|---|
| K=40000, ACC_W=20 (true limit 31) | reject | **rejected**, message names the real bound |
| K=31, ACC_W=20 | accept | accepted |
| K=32, ACC_W=32 | accept | accepted |

**Note:** `msa_param_check.sv` is **not yet instantiated inside `msa_tile`**.
It has to be instantiated separately by whoever builds a tile. This is a
remaining gap and is listed in `LIMITATIONS.md`.

## 5. Coverage — honest assessment

| area | covered | evidence |
|---|---|---|
| MSA arithmetic vs model | **yes**, 6,976 comparisons | shipped suite |
| MSA saturation reachable | **yes**, ACC_W=20/K=31 | B3 |
| Grouped overflow | **yes** | B1 |
| Sticky + reset | **yes** | earlier sticky test + B4 |
| Mutation of rounding | **yes**, caught | shipped mutation step |
| Mutation of B1 fix | **yes**, caught | this phase |
| Formal P1–P4 | **yes**, depth 14 | shipped sby |
| **Grouped tile formal** | **NO** | only `tb`-level |
| **Multi-tile composition** | **NO** | no top level exists |
| **Backpressure / ready** | **NO** | protocol not implemented in this tile |
| **INT5 MAC RTL vs model** | **NO** | E1 equivalence was software-only |

**The last row matters.** E1 proved MSA ≡ MAC mathematically in Python, but the
`int5_mac_tile.sv` RTL itself was never simulated against the model. Its
synthesis results were used; its arithmetic was not verified in RTL. That is a
real gap and is listed in `LIMITATIONS.md`.

## 6. Files

`VERIFICATION/tb_b1_grouped.cpp`, `VERIFICATION/tb_b34_tile.cpp`,
`VERIFICATION/run_regression.sh`, `LOGS/reg_b1.log`, `LOGS/reg_b34.log`.
