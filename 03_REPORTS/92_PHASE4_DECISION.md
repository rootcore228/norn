# PHASE 4 — FINAL DECISION

**Date:** 2026-11-15
**Thresholds frozen in `CONTRACT.md` §8 before any experiment ran. Not changed afterwards.**

---

## The headline, corrected

The first draft of this decision said "Gate 1 fails on INT4, so run one more experiment."
The complete dataset changes that. There are now **three measured precision points against
the same baseline**, and they separate cleanly:

| configuration | PPL ratio | 95% CI | gate |
|---|---|---|---|
| **Architecture C** (INT8 w, exact acts, σ=0.01) | **1.004** | **[1.001, 1.007]** | **PASS strict** (bar 1.05) |
| INT8 + σ=0.03 analog noise | 1.012 | — | PASS (bar 1.15) |
| INT8, group-128 or per-channel | 1.001 / 1.003 | — | PASS strict |
| **INT4 group-128** | **1.243** | [1.029, 1.521] | **FAIL** |
| INT4 group-32 | 1.117 | [0.920, 1.370] | marginal |
| INT4 per-channel | 1.226–1.522 | — | **FAIL** |
| 4-bit activation DAC | 26,604 | — | catastrophic |

**Group-128 was the last hope for 4-bit and it did not work.** A full grouping sweep from
per-channel down to lossless shows INT4 needs `group <= 32` to reach 1.15 and `group ~ 8`
to reach 1.05 — i.e. effectively lossless, which defeats the purpose. **INT8 is the
specification.**

**Architecture C passes Gate 1 at the strict threshold with a measured 20-window run.** The
array's own cost is 0.2–1.2%; INT4's is 22.6%; the 4-bit DAC's is 26,604×.

---

## The ten required answers

### 1. Gate 1 — did it pass?

**FAIL as specified, PASS with INT8 weights.**

**NO as specified (INT4) — YES as Architecture C should be specified.**

The spec said INT4: ratio **1.226** at 20 windows, CI [1.207, 1.243] — outside the 1.20 fail
threshold.

With the corrected spec — INT8 weights, exact (digital) activations, σ=0.01 device noise —
the full architecture measures:

```
PPL       19.393   (baseline 19.320)
ratio     1.004    CI [1.001, 1.007]
SQNR      27.3 dB
agreement 0.972    next-token vs fp32
```

**That is inside the strict 1.05 threshold.** Architecture C passes Gate 1 when specified
correctly.

### 2. Gate 2 — did it pass?

**YES, conditionally.**

813 tokens/s at 7B batch-1 (defensible figure; range 0.3–24,038 depending on tile
parallelism). Threshold 10 tok/s. Margin ≥81×.

Condition: **≥10 tiles in flight.** At 1 tile, 1.18 tok/s — fail.

The conservation law shows **3.4 converters** of capacity are needed for 10 tok/s against
268,800 present: 79,000× headroom. Converters were never the constraint.

### 3. Gate 3 — did it pass?

**NO — FAIL.**

| arm | ratio | gate |
|---|---|---|
| B (multi-level DAC, 6-bit ADC) | 1.383× | FAIL |
| C (bit-serial, 4-bit ADC as shipped) | 1.856× | passes |
| **C at equal 6-bit ADC (re-run)** | **1.373×** | **FAIL** |

The 1.856× came entirely from charging the bit-serial arm a 4-bit converter while its
competitor got 6-bit. Converter bias scales as 2^bits, so that difference *is* the gap.

**Re-run completed** (`coord_gate3_equal.json`): at equal converters the bit-serial
advantage falls to 0.7% and **Gate 3 fails at 7B (1.373×), 13B (1.439×), and everywhere in
the pessimistic set.**

### 4. Should Analog CIM be retained?

**YES — and now on measured grounds, not hope.**

The array costs **1.0% PPL** and **1% of system energy**. It is not the bottleneck in any
dimension Phase 4 measured. Nothing argues for removing it.

**What must change is the specification, not the array:**

- **INT8 weights, not INT4** (ratio 1.002 vs 1.226)
- **digital activations** — the 4-bit DAC gives ratio 26,604
- **bit-serial input encoding** — identical accuracy, no multi-level DAC
- **shared ADC bank**, 1:64 per tile or pooled 1:256

Cost of the INT8 change: **memory doubles**, 57.19 GB → 112.65 GB for 100B, i.e. 5 → 10
reticle-limited dies.

### 5. Should the activation encoding change?

**YES — digital value, bit-serial physical drive.**

The measurement that forces this: a **4-bit activation DAC gives PPL ratio 26,604**. Even a
10-bit DAC gives 2.811. The DAC is not a tuning parameter, it is a cliff.

`bit_serial` gives **identical SQNR** to a multi-level DAC at the same bit count
(5.69/14.88/26.35/38.23/50.25 dB at 4/6/8/10/12 bits) with 1-bit switches instead of a
b-level converter. Agent 4's independent energy model: 1.38× → 1.86× on that change alone.

### 6. Optimal ADC sharing ratio?

**1:64 per tile, or pooled 1:256.**

| config | converters | static bias | 7B tok/s |
|---|---|---|---|
| 1:8 | 102,400 | 215 W | 51,398 |
| 1:64 per tile | 6,400 | 13.4 W | 8,661 |
| **pooled 1:256** | **400** | **3.36 W** | **44,138** |

Pooled is 4× cheaper than per-tile at higher throughput. Pure scheduling, no accuracy cost.

### 7. Advantage over NVM-resident digital?

**Undetermined, and the array is not where it lives.**

| scenario | 7B ratio |
|---|---|
| Optimistic | 1.35× |
| Realistic | 1.86× → **1.38×** at equal converters |
| Pessimistic | 0.38× |

Robust across all scenarios:
- vs **DRAM-fed**: **40–60×** — from residency, not analog
- array share of energy: **~1%**
- advantage **rises** with NVM read cost (fewer bits read)
- advantage **falls** with context: cliff at 1,526 tokens, asymptote 1.02×

### 8. Is 100B realistic?

**NO — and INT8 makes it worse.**

| | INT4 | INT8 |
|---|---|---|
| provisioned | 57.19 GB | **112.65 GB** |
| dies at 28 nm | 5.0 | **9.9** |
| total chips (Agent 3) | 538 | worse |
| L1 LoRA r=8, all linear | 295 MB | 295 MB |
| attention share of memory | 29% | 29% |

**538 chips ends the 100B configuration on its own.** And Gate 1 requires INT8, which doubles
the memory. 100B is not a product at this precision.

### 9. First hardware prototype?

**One tile, 128×256, on an MPW shuttle.**

A characterised ROM macro, digital rows with bit-serial drive, one shared ADC bank at 1:32, a
digital reference path, and σ/IR-drop structures.

**Purpose:** the only remaining measurement that matters — real device σ, real converter
energy, real IR drop.

**Do not prototype 100B. Do not prototype multi-chip. One tile.**

### 10. Next step?

**Retarget from INT4 to INT8, and re-close Gate 3 at that precision.**

The precision change is not a small edit — it doubles memory and changes the whole memory
hierarchy. It must be re-costed:

| # | task | cost | decides |
|---|---|---|---|
| 1 | group-128 INT4 at 20 windows | 1 afternoon | whether INT4 can be rescued (halves memory) |
| 2 | Re-close Gate 3 with INT8 weights, equal converters, realistic leakage | 2 days | the real energy ratio at the viable precision |
| 3 | Digital-accumulation bandwidth model | 2 days | whether Gate 2's pass survives |
| 4 | Re-run the DAC sweep to confirm ratio 26,604 | 1 hour | whether that number is an artefact |
| 5 | Single-tile MPW prototype | months | everything physical |

**Step 1 first**: if group-128 INT4 reaches ≤1.15, the memory budget halves and 100B comes
back into range. That is worth one afternoon before committing to INT8.

---

## The gates, as measured

```
GATE 1   FAIL at INT4 (1.226)
         PASS at INT8 (1.002), and PASS with analog noise (1.012)
GATE 2   PASS  — 813 tok/s, needs ≥10 tiles in flight
GATE 3   FAIL  — 1.379× at equal converters
```

---

## What Phase 4 established

**Three things that were previously unknown, all now measured:**

1. **The analog array costs 1% of PPL and 1% of energy.** Four phases assumed it was the hard
   part. It is not.
2. **The 4-bit activation DAC destroys the model** (ratio 26,604). This single measurement
   explains the entire architecture history — it is why K-8 used digital activations and why
   Norn's choice was fatal.
3. **INT8 weights pass, INT4 weights fail** at this model scale and protocol. The boundary
   between them is where the architecture decision lives.

**One thing remains unknown that could change everything:**

Whether **group-128 INT4** reaches ≤1.15. K-8's evidence says it might. Nobody has run it at
this protocol. It is one afternoon of work and it determines whether the memory budget is
50 GB or 100 GB.

---

## Recommendation

```
Do not proceed to ASIC.
Keep Analog CIM — it is measured at 1% cost.
Change the specification: INT8 weights, digital values, bit-serial drive, shared ADC.
Run group-128 INT4 before committing to the 2× memory.
```

The architecture is viable. The specification it was carrying was not. That is a much better
position than Phase 3 left it in — and it is the first time in this programme that the analog
array has been measured on a real pretrained model and found innocent.
