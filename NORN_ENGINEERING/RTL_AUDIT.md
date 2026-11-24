# RTL Audit — NORN_NEXT_COPY

**Agent C.** All work done on `NORN_ENGINEERING/NORN_NEXT_COPY/`. The original
`NORN_NEXT/` was not modified and is verified byte-identical (35 files,
0 sha256 failures).

Toolchain: `Verilator 5.048 2026-04-26`, `Yosys 0.62 (git sha1 v0.62)`,
`Python 3.13.15`, `numpy 2.5.4`. All logs in `logs/`.

---

## 1. What was reproduced

| check | command | result | level |
|---|---|---|---|
| reference model properties | `run_verif.sh sim` | 6/6 groups | **REPRODUCED** |
| msa_tile bit-exact | same | 3,968 channel comparisons, 0 mismatches | **REPRODUCED** |
| msa_tile_grouped bit-exact | same | 3,008 comparisons, 0 mismatches | **REPRODUCED** |
| lint `-Wall` clean | same | 0 warnings, both tiles | **REPRODUCED** |
| formal P1–P4 | `run_verif.sh formal` | pass, bounded depth 14 | **REPRODUCED** |
| synthesis | `run_verif.sh synth` | `$mul`=144 = 2^B·K+M, 0 latches | **REPRODUCED** |
| mutation ×3 | `run_verif.sh mutation` | 3/3 caught | **REPRODUCED** |

**The headline claim of the project is confirmed**: the RTL matches an
independent Python model bit-exactly, and the multiplier count follows
`2^B·K + M` exactly.

## 2. Formal proofs are NOT vacuous

I re-ran the vacuity test independently:

```
break RND_POS 2048 -> 2047   (one-LSB rounding bug)
sby -f verification/formal/msa_props.sby
-> Status: FAIL at msa_props.p4_round_half_away, step 10
```

The property has teeth. This matters because in the previous session the
harness *was* vacuous (all-zero codebook) and only mutation testing found it;
the fix is still in place and still effective.

## 3. NEW FINDING — the saturation path is dead at the shipped shape

This is the most important RTL result of this audit.

At the shipped configuration `B=5, K=32, ACT_W=LVL_W=8, ACC_W=32`:

```
max|acc|          = 32 * 128 * 128 = 524,288 = 2^19
max|acc * scale| / 4096 = 524288 * 32767 / 4096 = 4,194,176
int32 max         = 2,147,483,647
```

**4.19e6 < 2.15e9**, so the scaled result can never leave the ACC_W container.
`ovf_o` and the saturating branch are **unreachable** at this shape, which means
**all 62 shipped vectors would pass even with a completely broken saturator.**

This is the same defect class the project's own `02_CLAIMS.md` records as D4
("checks that cannot fail").

## 4. New tests that close the gap

Three new artefacts, all in this directory, none touching the original RTL:

| file | purpose |
|---|---|
| `audit/rtl_independent_checks.py` | int8 boundaries, overflow reachability, rounding exhaustive over 10,001 values, saturation bounds, multiplier formula |
| `audit/gen_saturation_vectors.py` | vectors at `ACC_W=20, K=31` where overflow IS reachable |
| `fpga/tb_msa_saturation.cpp` | runs those vectors against the real RTL |
| `fpga/tb_msa_overflow_sticky.cpp` | verifies sticky semantics AND reset |

Why `ACC_W=20, K=31`: the smallest shape where overflow occurs while the
tensor ports stay at 5 KB, so Verilator builds it in seconds.

```
max|acc| = 31 * 128 * 128 = 507,904
scaled   = 507904 * 32767 / 4096 = 4,063,108  >  2^19-1 = 524,287
```

### Results

```
msa_tile saturation @ K=31, ACC_W=20:
  vectors 5   arith mismatches 0   flag mismatches 0   -> PASS

sticky overflow contract:
  after overflow vector, ovf       = 1   ok
  after clean vector, ovf sticky   = 1   ok
  during reset, ovf                = 0   ok
  after reset released, ovf        = 0   ok
  clean vector after reset, ovf    = 0   ok
  overflow after reset, ovf        = 1   ok   -> PASS
```

**The saturator and the sticky flag are correct.** They were simply never
exercised before.

## 5. NEW FINDING — reset destroys the codebook

Discovered while writing the sticky test: `rst_ni` resets the level registers
along with everything else. After a warm reset the codebook is all zeros, so
every product is zero and **no output means anything** until the host reloads
the 32 levels.

This is not a bug — it is a design property that was undocumented. It matters
for any driver that resets the device mid-session. It is now recorded here and
in `ENGINEERING_DECISION.md` as a driver requirement.

## 6. Bugs found in MY OWN test code (recorded, not hidden)

| # | bug | symptom | fix |
|---|---|---|---|
| 1 | sign-extended `ACC_W`-bit output from bit 31 instead of bit `ACC_W-1` | 32 phantom arithmetic mismatches at `ACC_W=20` | extend from bit 19 |
| 2 | expected per-vector `ovf`, but the flag is sticky | 3 phantom flag mismatches | cumulative expectation |
| 3 | expected overflow after reset without reloading the codebook | 1 phantom mismatch | reload, and document the property |

All three were test-harness errors, not RTL errors. They are listed because a
project that reports no bugs in its own test code is not looking.

## 7. Still BLOCKED

| item | reason |
|---|---|
| mid-transaction reset behaviour | `reset.py` contract exists in `05_CODE/norn/digital` (51 tests) but is **not wired to `msa_tile.sv`** |
| index-port bandwidth `M·K·B` | the real constraint on tile width (`TECHNICAL_SPEC.md` §4.1); needs FPGA, not simulation |
| timing / fmax | needs a real FPGA toolchain target; Yosys generic synthesis gives no fmax |
| multi-tile composition | no top-level exists yet |

## 8. Verdict on RTL maturity

**What is solid:** the arithmetic datapath. Bit-exact against an independent
model, formally checked, mutation-tested, and now saturation-tested at a shape
where saturation is reachable.

**What is missing:** anything above the tile. There is no top level, no memory
interface, no controller, no attention engine, no vector unit. The tile is a
verified component, not a system.
