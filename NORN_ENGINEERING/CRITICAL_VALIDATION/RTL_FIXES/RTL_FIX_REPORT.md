# RTL Fix Report — CRITICAL VALIDATION

**Date:** 2026-11-26. Work on `NORN_ENGINEERING/NORN_NEXT_COPY/` only.
Original `NORN_NEXT/` was **not** modified (verified: 35 files, sha256 clean).

Three real bugs found and fixed, each proven by a test that fails before the
fix and passes after. Regression: all four verification stages green.

---

## C1 — `msa_tile_grouped.sv`: group saturation lost its overflow flag

### The bug

Line 172 computed a per-group `ovf` and used it to saturate that group's
scaled value — but never OR-ed it into `ovf_sum`, which feeds `ovf_o`. Line 205
only checked overflow of the **final sum**.

Consequence: a group whose scaled result saturated produced a **silently wrong
value with `ovf_o = 0`**, because the sum of saturated groups usually still
fits.

### Proof (before the fix)

`tests/gen_grouped_overflow.py` builds vector v1 where:
group 0 saturates to 524,287, group 1 has scale 0, sum = 524,287 < 2²¹.

```
$ tb_grouped_overflow +vec=tests/vectors/grouped_overflow.txt
  v1 ovf rtl=0 want=1 <-- WRONG  out[0]=524287 want=524287
  flag mismatches 1 (of which on ovf=1: 1)
  RESULT: FAIL
```

### The fix

```verilog
// per group, alongside the existing saturation:
assign govf_all[gi][gg] = ovf;

// and in the sticky path:
wire ovf_any = |ovf_sum | |ovf_grp_ch;   // was: |ovf_sum
```

### Proof (after)

```
  v1 ovf rtl=1 want=1 ok  out[0]=524287 want=524287
  arith mismatches 0   flag mismatches 0
  RESULT: PASS
```

**Test that catches it:** `tests/tb_grouped_overflow.cpp`, vector v1.

---

## C2 — `msa_ref.py` `GroupedTile.step()` diverged from the RTL

### The bug

The Python model computed `gscaled = round_shift(gacc * scale)` with **no
saturation and no group flag**. The RTL both saturates and (after C1) flags.
Model and RTL therefore disagreed on exactly the cases that matter, which is
the worst possible state for a "reference" model.

### The fix

```python
gscaled, govf = saturate(round_shift(gacc * self.scales[g]), self.ACC_W)
ovf_any |= govf
```

Also removed a dead `sum_w` local that was never used.

### Proof

After the fix, the shipped grouped testbench (3,008 comparisons) still passes,
and the new overflow vectors agree between model and RTL.

**Found by:** comparing the model line-by-line against the RTL after C1, not by
a failing test — which is why the grouping audit mattered.

---

## C3 — `MAX_SAFE_K` computed from package constants, not instance parameters

### The bug

Both tiles did:

```verilog
localparam int MAX_SAFE_K = msa_pkg::MAX_SAFE_K;   // computed from ACC_W=32
```

`msa_pkg::MAX_SAFE_K` uses the package's `ACC_W = 32`, so its value is 131,071
**regardless of the instance's accumulator width**. A tile instantiated with
`-GACC_W=20`, whose true limit is **K = 31**, therefore accepted `K = 40000`
and would have overflowed silently.

This was not theoretical: the saturation tests in the previous phase run at
`ACC_W=20, K=31`, exactly the configuration where the stale constant is most
dangerous.

### The fix

```verilog
localparam int MAX_SAFE_K =
    ((1 << (ACC_W - 1)) - 1) >> ((ACT_W + LVL_W) - 2);
```

computed from **this instance's** parameters, in both tiles. The now-unused
`msa_pkg::MAX_SAFE_K` and `PROD_W` were removed from the package (a constant
that nothing reads is how a stale value survives).

### A second problem found while fixing it

Putting `$error` inside `msa_tile` does not work with Verilator: it unrolls the
generate loops (which depend on K) **before** evaluating the generate-if, so a
large illegal K fails with "Unrolling generate loop took too long" instead of
reporting the real error.

Therefore the check was extracted into a loop-free module,
**`rtl/msa_param_check.sv`**, which any front end can reach:

```
$ verilator --lint-only -GK=40000 -GACC_W=20 -GM=32 rtl/msa_param_check.sv
%Warning-USERERROR: K=40000 exceeds accumulator bound 31 for ACC_W=20 ...
$ verilator --lint-only -GK=31 -GACC_W=20 -GM=32 rtl/msa_param_check.sv
(no error)
```

### Proof

| shape | before | after |
|---|---|---|
| K=40000, ACC_W=20 | accepted silently | **rejected** |
| K=31, ACC_W=20 | accepted | accepted |
| K=32, ACC_W=32 | accepted | accepted |

**Test that catches it:** `rtl/msa_param_check.sv` elaborated at the two shapes
above.

---

## C4 — Reset behaviour (verified, no bug)

Reset clears **all** state including the codebook:

```
rst_ni low  -> ovf_o = 0, result_valid_o = 0, all level registers = 0
rst_ni high -> flag stays 0 until a new overflow occurs
```

**Driver obligation:** after any reset the host must reload the 32 codebook
entries and the per-group scales, otherwise every product is zero and the tile
outputs meaningless data. This was undocumented before; it is a driver
contract requirement, not an RTL bug.

Verified by `tb_msa_overflow_sticky.cpp` (6 assertions, all pass).

---

## C5 — Saturation regression suite

New tests covering paths the shipped 62 vectors provably cannot reach:

| case | file | result |
|---|---|---|
| positive overflow, saturates to +524287 | `tb_msa_saturation` v0 | PASS |
| negative overflow, saturates to −524288 | `tb_msa_saturation` v1 | PASS |
| identity scale, no overflow | v2 | PASS |
| small magnitude, no overflow | v3 | PASS |
| mid scale, no overflow | v4 | PASS |
| **group** overflow with sum in range | `tb_grouped_overflow` v1 | PASS (after C1) |
| group overflow, scale 0 on other group | v2 | PASS |
| negative group overflow | v3 | PASS |
| control, no overflow anywhere | v4 | PASS |
| sticky across vectors + reset + re-arm | `tb_msa_overflow_sticky` | PASS |

---

## Regression after all fixes

```
run_verif.sh sim        exit=0  5 PASS  0 FAIL    (6,976 bit-exact comparisons)
run_verif.sh formal     exit=0  1 PASS  0 FAIL    (P1-P4, bounded 14)
run_verif.sh synth      exit=0  3 PASS  0 FAIL    (\$mul == 2^B*K+M, 0 latches)
run_verif.sh mutation   exit=0  4 PASS  0 FAIL    (3/3 mutations caught)
```

Logs: `logs/24_regress_sim.log`, `25_regress_after_model_fix.log`,
`27_final_*.log`.

## Files changed (all inside NORN_NEXT_COPY)

| file | change |
|---|---|
| `rtl/msa_tile_grouped.sv` | C1 fix: group overflow reaches `ovf_o`; C3 fix: per-instance bound |
| `rtl/msa_tile.sv` | C3 fix: per-instance bound |
| `rtl/msa_pkg.sv` | removed stale `MAX_SAFE_K` and `PROD_W` |
| `rtl/msa_param_check.sv` | **new**: loop-free elaboration check |
| `verification/model/msa_ref.py` | C2 fix: group saturation + flag |

## What the original audit got right and wrong

| audit claim | verdict |
|---|---|
| C1 group overflow lost | **CONFIRMED** — exact, reproducible |
| C2 Python model diverges | **CONFIRMED** — model lacked group saturation entirely |
| C3 MAX_SAFE_K from package | **CONFIRMED** — and worse than stated: K=40000 accepted at ACC_W=20 |
| C4 reset clears codebook | **CONFIRMED**, and it is a driver contract, not an RTL bug |
| C5 saturation untested | **CONFIRMED** — now covered |

All five audit findings were real. None was a false positive.
