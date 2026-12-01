# Phase 5 — Can the Analog Array Hold INT8 Weights?

**Status: SIMULATED.** Real nodal solves in the project's own solver
(`simulator/analog/backend.py` → `solve_nodal`). Every nonideality is a model
parameter, not a measurement.

## Why this had to be measured

Phase 5's energy result is that Gate 3 passes at INT8 and fails at INT4
(`coordinator_precision_frontier.py`: 7B moves 1.383× → 2.227×). Gate 1 requires
INT8 because INT4 fails accuracy.

That argument silently assumes the analog array **can hold 8-bit weights**. The
energy model takes `weight_bits` as a free knob. Nothing had ever programmed the
array with 8-bit weights and measured what came back.

Phase 2's audit already flagged the neighbour of this assumption: a 4-bit ReRAM
element with 16 levels stable across process spread is not demonstrated. An 8-bit
element needs 256 levels. If the array cannot deliver INT8 fidelity, then the
2.227× belongs to hardware that does not exist.

`experiments/phase5/can_analog_hold_int8.py` → `raw_data/phase5/coord_analog_int8.json`.

Method: Gaussian weights with the statistics measured on a real Qwen2.5-0.5B FFN
row (std 0.021, crest factor 3.8, no outliers) — a uniform distribution would
flatter the quantiser. 4 seeds, median reported. Targets from Gate 1's own
measurements: **INT8 needs ≥30.24 dB** (measured 1.002 PPL ratio), **INT4 needs
≥13.56 dB** (measured 1.226).

---

## 1. The precision ladder

| K | weight bits | device levels | exact? | SQNR | vs target |
|---:|---:|---:|:--:|---:|---|
| 32 | 4 | 15 | yes | 18.02 dB | PASS (needs 13.56) |
| 32 | 4 | 29 | yes | 17.94 | PASS |
| 32 | 4 | 32 | **no** | 18.59 | PASS |
| 32 | 6 | 63 | yes | 28.76 | — |
| 32 | 6 | 64 | **no** | 26.83 | — |
| 32 | 8 | **255** | yes | **35.36** | **PASS (needs 30.24)** |
| 32 | 8 | 509 | yes | 36.53 | PASS |
| 64 | 4 | 15 | yes | 18.03 | PASS |
| 64 | 4 | 29 | yes | 17.66 | PASS |
| 64 | 8 | **255** | yes | **34.50** | **PASS** |
| 64 | 8 | 509 | yes | 35.70 | PASS |

**Verdict on the core question: yes, the array can hold INT8 weights** — at
34.5–35.4 dB, above the 30.24 dB that Gate 1's INT8 result implies. The 4-bit
rows confirm the project's consistent picture (18 dB, comfortably above the
13.56 dB that INT4 needs for *weights alone*, which is exactly why Phase 4's INT4
failure had to come from the activation DAC and the converters rather than from
weight storage).

Note the ladder behaviour, consistent with the modular exactness law
`(L−1) % (2^b − 2) == 0`: at 6 bits, L=63 beats L=64 by 1.9 dB. At 8 bits,
L=509 beats L=255 by 1.2 dB. Small, real, and in the predicted direction.

---

## 2. The converter becomes the limit

INT8 weights, L=255, K=N=64:

| ADC | SQNR |
|---:|---:|
| 6 bit | **24.86 dB** ← below the 30.24 dB INT8 needs |
| 8 bit | **34.50 dB** |
| 10 bit | 35.63 dB |
| 12 bit | 35.21 dB |

**An 8-bit weight array needs an 8-bit column converter.** At 6 bits the converter
costs 9.6 dB and drops the array below the accuracy INT8 requires. This is a
coupling Phase 4 never priced: it costed INT8 weights against a 6-bit converter.

That matters because an 8-bit ADC is 4× the area and 4× the static bias of a 6-bit
one in this model. `coordinator_precision_frontier.py` shows what that does to
Gate 3 at 7B with KV on chip:

| weights | ADC | devices/w | R | ratio | die mm² | fits | converter static |
|---:|---:|---:|---:|---:|---:|:--:|---:|
| 4 | 6 | 2 | 32 | 2.197 | 716 | ✓ | 13.52 W |
| 8 | 6 | 2 | 32 | 2.820 | 804 | ✓ | 13.52 W |
| **8** | **8** | **2** | **32** | **1.496** | 1,615 | ✗ | 54.07 W |
| 8 | 8 | 2 | 64 | 2.175 | 1,074 | ✗ | 27.03 W |
| **8** | **8** | **2** | **128** | **2.815** | **804** | **✓** | 13.52 W |
| 8 | 8 | 8 | 128 | 2.204 | 1,059 | ✗ | 13.52 W |
| 8 | 10 | 2 | 128 | 1.491 | 1,615 | ✗ | 54.07 W |

**Conclusion: at INT8 with the converter resolution the array actually needs, the
7B hybrid passes Gate 3 (2.815×) only at R=128 sharing, with a converter-per-128-
columns bank, on 804 mm² of an 858 mm² reticle, assuming a 256-level device.**
Every looser sharing ratio fails on area, not on energy.

This is a much narrower design point than "Gate 3 passes at INT8" sounds. It is
real, it is reachable in principle, and it demands four things at once: a
256-level device, an 8-bit converter at 1:128 sharing, ≤1 Ω wire segments, and
tight area control.

---

## 3. What sets the ceiling

Two probes, because "35 dB" needed an explanation rather than a shrug.

**(a) The device is not the limit.**

| σ_rel | INT8 (L=255) | INT4 (L=15) |
|---:|---:|---:|
| 0.000 | 35.53 dB | 19.54 dB |
| 0.010 | 35.02 | 19.23 |
| 0.030 (default) | 34.94 | 18.50 |
| 0.050 | 34.75 | 16.65 |

Removing device variation entirely buys 0.6 dB at INT8. Programming spread is
almost irrelevant once the format itself is the error source — the same
conclusion Phase 2 reached from the other direction (device variation worth only
0.04 dB at K=64).

**(b) The residual gap is the crest factor, not a bug.**

With wire resistance, spread and converter INL all zeroed, ADC and DAC at 12 bits:

| bits | measured | textbook uniform quantiser (6.02b + 1.76) | gap |
|---:|---:|---:|---:|
| 4 | 19.32 dB | 25.8 dB | −6.5 |
| 6 | 31.52 | 37.9 | −6.4 |
| 8 | 44.21 | 49.9 | −5.7 |

A constant ~6 dB offset across three formats is the signature of a fixed
geometric factor, not a per-format defect. It is the crest-factor penalty: the
per-channel scale is set by `max|w|` over K=64 samples (~3.2σ for a Gaussian),
while the textbook figure assumes a full-scale sinusoid. Phase 1 measured the
same class of offset. Recorded, not "fixed" — it is correct behaviour for this
scaler.

---

## 4. IR drop: the wall INT4 did not have

INT8, L=255, act=12, ADC=12, σ=0.03:

| wire R per segment | SQNR |
|---:|---:|
| 0 Ω | 40.56 dB |
| **1 Ω** | **34.94 dB** |
| 5 Ω | 22.41 dB |
| 20 Ω | 11.84 dB |

**INT8 weights degrade 6 dB per ~4× of wire resistance, and fail the 30.24 dB
target somewhere between 1 Ω and 5 Ω.** Phase-2's crossbar work used 0.1–500 Ω
wire sweeps and found IR drop worth only ~0.3 dB *at 4 bits / K=64*, where the
format error dominated. At 8 bits the format error falls by 20 dB and IR drop
becomes a first-class limit.

This is the single most important physical constraint Phase 5 has found: **the
INT8 configuration that fixes Gate 1 makes Gate 3's array far more sensitive to
parasitic resistance than Phase 2's data suggested.** A 7B INT8 tile at K=512
needs its worst-case row-column path under a few ohms, which is a metal-stack
requirement no current NVM macro meets.

---

## 5. What this means for the verdict

Gate 3's Phase-4 failure was an artefact twice over (§`ENERGY_AUDIT.md`): a 200 MB
SRAM constant, and INT4 pricing. Correcting both, the hybrid passes at 7B.

But the corrected pass has a **narrower physical basis** than the failure did:

| Requirement | INT4 (Phase 4's assumption) | INT8 (Gate 1's requirement) |
|---|---|---|
| device levels | 15–32 | **255** |
| column converter | 6 bit | **8 bit** |
| converter sharing | any | **≥128:1** |
| wire resistance | ~5 Ω tolerable | **≤1–2 Ω** |
| die at 7B | 716 mm² | 804 mm² |
| Gate 3 ratio | 2.197× | 2.815× |

Every row in the right column is harder except the ratio. **The architecture's
energy case is better at the precision its accuracy case requires, and its
physical case is worse.** Both statements are true and both belong in the report.

---

## 6. Files

| Path | What |
|---|---|
| `experiments/phase5/can_analog_hold_int8.py` | the ladder, converter sweep, calibration sweep |
| `raw_data/phase5/coord_analog_int8.json` | all rows |
| `scripts/phase5/coordinator_precision_frontier.py` | the energy side, including ADC-resolution coupling |
