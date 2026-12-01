# Norn Verification Plan

**Principle:** a check that cannot fail is not a check. The old project shipped
RTL whose ADC input was the constant `0xABABABABABABABAB`, and four of seven
"verification checks" could not fail (`../02_CLAIMS.md` D4). Every gate below is
therefore paired with a **mutation** that the gate must reject, and the mutation
is run automatically (`scripts/run_verif.sh` step 8).

---

## 1. The ladder

```
 L1  reference model self-check          python          no tools needed
 L2  RTL vs model, bit-exact             Verilator       62 + 47 vectors
 L3  lint clean, -Wall                   Verilator       warnings are errors
 L4  synthesis: multiplier + latch census Yosys          formula vs cells
 L5  formal properties, bounded           SymbiYosys      P1-P4, depth 14
 L6  mutation: the suite must reject bugs Verilator      3 injected defects
 ────────────────────────── hardware boundary ──────────────────────────
 L7  on-board bit-exactness              FPGA            same vectors
 L8  timing closure                      Vivado          real fmax
 L9  token-identical to GPU              FPGA + host     greedy 512 tokens
 L10 measured energy                     shunt resistor  J/token
```

L1–L6 run today. L7–L10 require the board in `FPGA_ROADMAP.md` stage 4.

## 2. What each level actually proves

| level | proves | does **not** prove |
|---|---|---|
| L1 | the reference model is self-consistent | that the model matches the specification |
| L2 | the RTL implements the same function as the model | that either is *correct* for the task |
| L3 | no width/sign/lint defects at the source level | anything about timing or area |
| L4 | the multiplier count is `2^B·K+M`, no latches | standard-cell area, LUT count, fmax |
| L5 | 4 properties hold for all inputs at bounded depth | unbounded correctness |
| L6 | the suite rejects plausible bugs | that it rejects *all* plausible bugs |
| L7 | the design works on real silicon fabric | speed or power |
| L8 | it meets a clock | that the clock is useful |
| L9 | the numerics are right end-to-end | accuracy vs fp32 (see L10) |
| L10 | the energy claim | the retail product |

**L2 is the load-bearing level and its strength comes from the model being
independent.** `verification/model/msa_ref.py` was written from the specification,
not translated from the Verilog. Two implementations of the same spec agreeing
bit-for-bit on 6,976 comparisons is meaningful evidence; one implementation
checked against itself is not.

## 3. Test vector design

Random uniform vectors do not find arithmetic bugs. `gen_vectors.py` constructs,
by design:

| vector class | bug it catches | present |
|---|---|---|
| all zeros | mux out-of-range, stale accumulator | yes |
| `act=-128, level=-128` | sign handling at the negative extreme | yes |
| alternating signs | adder-tree sign extension | yes |
| single non-zero lane at k=0, K/2, K-1 | lane swap, off-by-one in the tree | yes |
| index pinned to 0 and to 2^B−1 | mux address clipping | yes |
| scale = 0, scale < 0, scale = 32767 | scaling edge cases | yes |
| unequal per-group scales | design reading only scale[0] | yes (grouped bench) |
| Gaussian at realistic magnitude | ordinary numerics | 36–48 vectors |

**Known gap:** the vector set does not currently reach a real accumulator
overflow, because at `B=5, K=32` overflow is **provably unreachable** (max
`|acc| = 524288 = 2^19`, and the widest product with a 16-bit scale is `2^34`,
inside int32). The saturation logic is therefore **unexercised**. That is stated
rather than papered over; a dedicated `ACC_W=24` variant would exercise it and is
an `OPEN_QUESTIONS.md` item (Q8).

## 4. Mutation results — the evidence the suite works

`[MEASURED]`, `scripts/run_verif.sh mutation`:

| mutation | expected | result |
|---|---|---|
| rounding constant `2048 → 2047` | reject | **caught** (12 mismatches) |
| sign extension replaced by zero-fill | reject | **caught** (3,613 mismatches) |
| adder leaf dropped (`tree[2i+1]` unused) | reject | **caught** |
| index slice shifted by 1 | reject | **caught at compile time** (out-of-range slice) |
| grouped tile reads `scale[0]` only | reject | **caught** (2,748 mismatches) |

Five of five rejected. A suite that passes everything and rejects nothing is the
failure mode this section exists to prevent.

## 5. Formal properties (`verification/formal/msa_props.sby`)

| id | property | falsified by |
|---|---|---|
| P1 | raw path never sets the overflow flag | (structural) |
| P2 | identity scale (4096) is exact | a rounding error at multiples of 4096 |
| P3 | zero activations give zero | a mux reading out of range |
| P4 | scale 0.5 rounds half away from zero | `RND_NEG = 2048` — **verified: fails at step 10** |

**A vacuity bug was found and fixed in this file, and the history matters.** The
first version tied the codebook load low, so every level was zero, every product
was zero, and all four properties passed — including with the rounding constants
set to zero. Mutation testing exposed it. The harness now loads **odd** codebook
levels, because with levels that are multiples of 8 every accumulator is even,
`acc/2` is an integer, and the rounding term is unobservable. With odd levels P4
has teeth and the mutation is caught.

**Bound, not proof.** Depth 14 bounded model checking proves the properties for
all input sequences of length ≤14 from reset. It is not an unbounded proof and is
not described as one.

## 6. Coverage — what is *not* covered

| item | status |
|---|---|
| `msa_tile` at `B=5,K=64,M=256` | **not simulated** — sim runs at `B=5,K=32,M=64` (same RTL, smaller params) |
| accumulator saturation | **unreachable at test shape** (see §3) |
| backpressure / `ready` handshake | **not implemented** in the reference tile |
| reset during a transaction | contract exists in `../05_CODE/norn/digital/reset.py` (51 tests); not wired to this RTL |
| clock-domain crossing | none exists yet |
| the grouped tile at `NG≠4` | only `NG=4` tested |
| attention, softmax, vector unit | **not implemented** |
| end-to-end model | **not implemented** |

## 7. Acceptance criteria before an ASIC

Ordered, and each is falsifiable:

1. **FPGA stage 5:** index bandwidth ≥ 400 GB/s achieved, or the tile shape is
   reduced. (`RISKS.md` R1)
2. **FPGA stage 7:** PPL-ratio < 1.05 on a 100M model with hardware softmax.
   (`RISKS.md` R3)
3. **FPGA stage 8:** 512 greedy tokens identical to a GPU reference.
4. **FPGA stage 9:** measured J/token within 2× of `PERFORMANCE_MODEL.md` §6.
5. **Software:** `OPEN_QUESTIONS.md` Q2 closed — 5-bit floor confirmed on ≥3B.
6. **Business:** `OPEN_QUESTIONS.md` Q1 closed — buyers pay for the speedup.

**Items 5 and 6 cost almost nothing and can invalidate the whole programme. They
should run before stage 4.**

## 8. How to run everything

```bash
cd NORN_NEXT
bash scripts/run_verif.sh              # all levels available today
bash scripts/run_verif.sh sim          # L1-L3 (about 3 minutes)
bash scripts/run_verif.sh synth        # L4
bash scripts/run_verif.sh formal       # L5 (about 15 s)
bash scripts/run_verif.sh mutation     # L6 (about 4 minutes)
../05_CODE/py scripts/exp_codebook_sqnr.py --out docs/data/codebook_sqnr.json
bash scripts/measure_area.sh           # multiplier census across shapes
```

A green run means every level executed and passed. A missing tool prints
`SKIPPED` and exits non-zero — never `PASS`.
