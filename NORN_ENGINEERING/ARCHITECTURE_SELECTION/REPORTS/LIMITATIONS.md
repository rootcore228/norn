# Limitations

**Date:** 2026-11-28. Every limitation that constrains the architecture
decision, with what it would take to close it.

---

## A. Hardware limitations that blocked experiments

### A1. No FPGA, no ASIC, no programmer — **blocking**

Re-verified this phase: no `vivado`, no `quartus`, no board, no JTAG. Every
"FPGA" number in this work is Yosys generic synthesis, and every ASIC number is
a transistor model.

**Consequence:** index bandwidth, fmax, and energy — the three numbers that
decide whether *any* architecture works — are all **L0**.

**Cost to close:** $389 board + $25 cable + $40 PSU = **$454**.

### A2. No GPU on this host — **blocking E3 at 1.5B**

Qwen2.5-1.5B evaluation was attempted twice:
- fp32: OOM / swap exhaustion (4041/4095 MB).
- bf16: memory stable, but did not reach the first format in 57 minutes at 455%
  CPU.

**Consequence:** every bit-width conclusion is **one model (0.5B)**.

**Cost to close:** a GPU, or ~6 hours of wall-clock on this machine for a
2-window screening run.

### A3. 13.8 GB RAM, 4 GB swap — **constraining**

The 0.5B sweeps fit. The 1.5B does not. The project's own earlier phase noted
that a 7B model does not fit at all.

---

## B. Methodological limitations in our own work

### B1. The INT5 MAC RTL was never simulated — **high severity**

E1 proved MSA ≡ INT5 MAC **in Python only**. `int5_mac_tile.sv` was
**synthesised** and its multiplier counts used, but its arithmetic was never
run against the model.

**A sign-extension bug in a 5-bit multiplier would not have been caught.**
This is the same class of gap as the saturation hole found earlier.

**Cost to close:** one day. Write a testbench, reuse the golden vectors.

### B2. `msa_param_check.sv` is not instantiated — **medium**

The parameter check exists as a standalone module because Verilator unrolls
K-dependent loops before evaluating the `$error` inside `msa_tile`. It only runs
if someone instantiates it.

**Cost to close:** one line in the tile, plus a test.

### B3. No grouped-tile formal properties — **medium**

P1–P4 cover `msa_tile`. `msa_tile_grouped.sv` has only a testbench.

### B4. Integer path stores exact integers in float64 — **low**

`xq.astype(np.float64) @ wrec.T` uses float64 storage of integer-valued data.
Max `|acc|` is 2^23 and float64 is exact to 2^53, so the sum is exact — but a
reviewer is right to call it a leak in a path described as "integer".

**Cost to close:** cast to int64. Cosmetic for accuracy, cleaner for the claim.

### B5. One corpus, two slices — **medium**

Both "segments" are disjoint slices of WikiText-2 test. Corpus-level variance
is not captured.

**Cost to close:** a second corpus (C4, PTB, a code corpus).

### B6. Bits and groups were compared on the test set — **medium**

The sweep selects formats by test-set PPL. That is standard in the literature
but it does mean the winner is chosen on the same data it is reported on. A
held-out split would be cleaner.

### B7. `INT8 g32` was not re-measured with CIs this phase — **low**

Quoted from an earlier 2-window run (1.0040). It does not affect the decision
(INT8 costs 30% more memory than INT6 for no measurable gain).

---

## C. Limitations in the conclusion itself

### C1. INT6's requirement is a one-model result

**The most important limitation.** If 1.5B tolerates INT5, the memory cost drops
12% and the "design for 6.25 b/w" recommendation weakens. Larger models usually
quantise better, so this is plausible — but it is **untested**.

### C2. All MSA cost figures are for B=5 (and projected for B=6)

If the eventual format is INT6, MSA's gather doubles. The MAC is unchanged. So
the conclusion strengthens with precision — but the exact B=6 MSA number was
projected, not synthesised.

### C3. The ASIC comparison is a transistor model, not layout

3.63× rests on: 8×5 multiplier = 400 tr, 2:1 mux = 4 tr, adder bit = 6 tr.
The sensitivity shows 2.86×–4.83× across multiplier costs 800–250. **The
conclusion holds across that range but has never been laid out.**

### C4. Energy is entirely unmeasured

Neither design has ever had its energy measured. The entire performance-per-watt
argument — which is Norn's raison d'être — rests on formulas.

### C5. Prefill was modelled, not measured

TTFT (1.0–3.3 s) comes from `max(compute, bandwidth)` with a 200 MHz clock that
has never been achieved.

---

## D. Things that could still change the decision

| finding | effect |
|---|---|
| INT5 passes at 1.5B | memory −12%, but MAC/​MSA comparison unchanged |
| ASIC layout shows muxes much cheaper than 4 tr | MSA could approach break-even; needs a PDK run |
| An ASIC process where multipliers cost >2,000 tr | MSA wins on area — no such library exists today |
| Index bandwidth < 100 GB/s | both architectures need a different tile shape |
| int8 KV costs >3% PPL | memory doubles, product economics change |

---

## E. What is honest to say

- The MSA-vs-MAC comparison is **solid at the structural level** (identical
  function, measured mux cost, confirmed multiplier formulas) and **modelled at
  the transistor level**.
- The precision result is **statistically sound on one model** and **unverified
  on any other size**.
- The system numbers (tok/s, TTFT, power, area) are **all L1 or L0**.

**No claim in this phase is above L3 (RTL simulation/synthesis).**
