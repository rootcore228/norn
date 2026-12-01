# Norn System Architecture

**Status.** Cost model and geometric specification. No silicon, no power meter, no
measured energy. Every joule below is **estimated** and traceable to
`experiments/a1/raw_data/roofline.json`.

**Target configuration, stated explicitly.** This document describes
`DEFAULT_SYSTEM` from `norn/core/architecture.py`:

| property | value |
|---|---|
| name | `norn-ref-1.3b` |
| chips | 16, 4×4 mesh |
| tiles per chip | 400 (20×20) |
| tile geometry | 512 rows × 512 cols, differential, 4-bit weights, 6-bit ADC, 4-bit DAC |
| physical devices per chip | 209,715,200 (400 × 512 × 512 × 2) |
| logical 4-bit weights per chip | 52.4 MB |
| total weight capacity | 839 MB (16 chips) |
| on-chip SRAM | 32 MB per chip = 512 MB total |
| die area per chip | 210.8 mm² (6.0 mm² array + 204.8 mm² ADC bank) |
| tile read latency | 6.407 ns (5.767 ns RC + 0.640 ns ADC) |
| estimated energy per MATVEC | 2.686 nJ (**10.25 fJ/MAC**) |
| targeted model | `llama-1.3b` preset: 1.364B params, 682 MB at 4 bits |

**The 7B preset does not fit this machine.** It needs 3.62 GB of weights, i.e. **70
chips** (69.1 by capacity, 70 by the script's `chips_needed` ceiling), and 14,759 mm²
of die area of which 14,336 mm² is ADC. So: the *reference* machine is a 1.3B-class
product; the 7B results in this document are what a 70-chip mesh would do, and they
should be read as a scaling projection, not a product.

---

## 1. Block diagram

```mermaid
graph TB
    subgraph HOST["Host / scheduler (digital, off-package)"]
        REQ[Request queue<br/>batch, seq_len]
        CTRL[Controller<br/>layer dispatch, KV policy]
    end

    subgraph CHIP["One Norn chip (210.8 mm2, 400 tiles)"]
        subgraph ARRAY["ReRAM crossbar array (6.0 mm2 of cells)"]
            T0["Tile 0<br/>512 x 512 differential<br/>524,288 devices"]
            T1["Tile 1 ... Tile 399"]
        end

        subgraph PERIPH["Analog periphery (204.8 mm2)"]
            DACB["Row DAC bank<br/>4-bit, one per row"]
            ADCB["Column ADC bank<br/>6-bit SAR, 204,800 converters"]
            TIA["TIAs<br/>virtual ground, 100 uW/col"]
        end

        subgraph DIG["Digital domain"]
            REQ2["Requant unit<br/>int32 -> int8, per-channel scale"]
            NL["Non-linear unit<br/>softmax, LayerNorm, SiLU, RoPE<br/>fp32"]
            SRC["SRAM 32 MB<br/>KV cache, activations, scales"]
            NOC["On-chip NoC<br/>4 TB/s aggregate"]
        end

        subgraph NAUU["NAUU (adaptive update)"]
            LORA["LoRA delta store<br/>rank-8 adapters"]
        end
    end

    subgraph OTHER["Other chips (x15)"]
        CHIP2["same die"]
    end

    REQ --> CTRL
    CTRL -->|"input vector (batch, K)"| DACB
    DACB -->|"row voltages 0.2 V"| ARRAY
    ARRAY -->|"column currents<br/>sum_k x[k]G[k,n]"| TIA
    TIA --> ADCB
    ADCB -->|"int codes"| REQ2
    REQ2 --> NL
    NL --> SRC
    SRC -->|"next layer input"| DACB
    LORA -->|"residual delta"| NL
    CTRL <-->|"layer placement"| NOC
    NOC <-->|"activations, 200 Gb/s/link"| CHIP2
    CTRL -->|"sampled token"| REQ
```

Read the diagram right-to-left as the loop that matters: the DAC bank drives rows, the
array does the multiply by Ohm's law and Kirchhoff's current law, the TIA converts
current to voltage, the ADC bank digitises, and everything after the ADC is ordinary
digital work on ordinary CMOS.

---

## 2. Component responsibilities

| component | owns | does not own | module |
|---|---|---|---|
| **Crossbar array** | storing weights as conductance; the MATVEC `y = Gᵀx` via KCL | precision, sign, addressing | `simulator/analog/crossbar.py` (A3) |
| **Row DAC bank** | converting a quantised input vector to row voltages | accumulation, storage | `simulator/analog/dac.py` (A3) |
| **Column TIA** | current→voltage at virtual ground; sets the ADC's input range | digitisation | `simulator/analog/` (A3) |
| **Column ADC bank** | one conversion per column per MATVEC; the single largest area and analog-energy term | any arithmetic | `simulator/analog/adc.py` (A3) |
| **Requant unit** | int32 → int8 with the per-output-channel scale; the only rounding point | accumulation | `norn/digital/` (A2) |
| **Non-linear unit** | softmax, LayerNorm, RoPE, SiLU, residual add, sampling — all fp32 | any linear algebra | `norn/runtime/transformer.py` (A4) |
| **SRAM** | KV cache, activations, per-channel scales, digital weights not in the array | weights that live in the array | `norn/memory/` (A4) |
| **NoC** | tile-to-tile and chip-to-chip movement of activations | storage | `norn/interconnect/noc.py` (A4) |
| **NAUU** | LoRA deltas as a residual so the base array is never rewritten | the base weights | `norn/adaptive_update/nauu.py` (A4) |
| **Controller** | layer placement, KV policy, request batching | arithmetic | `norn/controller/` (A4) |

Note what is **absent**: no component owns "accuracy". Precision is an emergent
property of DAC bits, device linearity, wire IR drop and ADC bits, and it is
*measured* (in SQNR, by A3) rather than specified. That is a deliberate structural
choice — a system that "guarantees 8 bits" would be lying about its own physics.

---

## 3. Memory hierarchy with real byte counts

For the `llama-1.3b` preset (1,364,197,376 parameters), all figures from
`norn.core.architecture`:

| level | capacity | energy per bit | what lives there | latency |
|---|---|---|---|---|
| **ReRAM crossbar** | 839 MB (16 chips × 52.4 MB) | 0 for read-in-place (weights are not read; they *are* the arithmetic) | FFN + attention weights, 4-bit | 6.407 ns per MATVEC |
| **On-chip SRAM** | 32 MB/chip, 512 MB total | 0.156 pJ/bit read, 0.313 pJ/bit write | KV cache, activations, fp32 scales | 1 cycle @ 1 GHz |
| **Off-chip DRAM** (competitor only) | unbounded | 20 pJ/bit (Horowitz) or 5 pJ/bit (HBM3) | weights in the DRAM-fed design | ~100 ns |

Byte counts for the 1.3B preset at 4-bit weights:

| item | bytes | derivation |
|---|---|---|
| total weights | **682.1 MB** | 1,364,197,376 × 4 / 8 |
| per decoder layer | 25.7 MB | 51,380,224 params ÷ 2 |
| — attention (q,k,v,o) | 8.4 MB/layer | 16,777,216 params ÷ 2 |
| — FFN (gate,up,down) | 17.3 MB/layer | 34,603,008 params ÷ 2 |
| — LM head | 32.8 MB | 32,000 × 2,048 ÷ 2 |
| — token embedding | 32.8 MB | 32,000 × 2,048 ÷ 2 |
| KV cache per token | 49,152 B | 2 × 24 layers × 2048 kv_dim × 4 bits / 8 |
| KV cache at seq=2048 | **100.7 MB** | 49,152 × 2048 |
| activations, one token, one layer | 16,384 B | 2048 × 8 B (fp32 round-trip) |
| per-channel scales, per layer | ~56 KiB | (4×2048 + 3×5632 + 2048) × 4 B |

**Observation that matters.** The KV cache at seq=2048 (100.7 MB) does not fit in one
chip's 32 MB SRAM. It fits comfortably in the 512 MB aggregate, but only if the
controller pins each layer's cache to the chip that owns that layer — a scheduling
constraint that A4 must honour, and one that H6's SerDes result says is currently
violated by the model's assumption of a per-layer activation broadcast.

---

## 4. One decode step, hop by hop, with bytes and joules

All from `roofline.json`, row `model="llama-1.3b", batch=1, arch="norn-hybrid"`.
Per-token totals: **3.275e-04 J**, modelled latency **5.80 µs** (lower bound).

| # | hop | bytes | energy | share |
|---|---|---|---|---|
| 1 | token embedding lookup (digital, SRAM) | 8 KiB | within `digital_sram` | — |
| 2 | × 24 layers: row DAC drive | 4 KiB / MATVEC × 132 | 1.298e-07 J | 0.04% |
| 3 | × 24: crossbar conduction (ideal bound) | 0 (weights don't move) | 2.150e-06 J | 0.66% |
| 4 | × 24: TIA + 6-bit ADC, 132 MATVECs | 132 × 2048 codes | 5.190e-06 J | 1.59% |
| 5 | × 24: digital NVM readout of attention + LM head | 8.4 MB + 32.8 MB | 2.287e-04 J | **69.8%** |
| 6 | × 24: attention score MACs (Q·K, A·V) | — | 4.538e-05 J | 13.9% |
| 7 | × 24: fp32 softmax/LayerNorm/SiLU/RoPE | — | 1.346e-05 J | 4.1% |
| 8 | × 24: KV cache read from SRAM | 100.7 MB | within `digital_sram` | — |
| 9 | × 24: activation broadcast across mesh | 16 KiB/layer | 3.146e-05 J | 9.6% |
| 10 | LM head + sampling (digital) | 32.8 MB readout | within hops 5, 6 | — |
| | **total** | **~783 MB moved** | **3.275e-04 J** | |

The full component breakdown as the ledger reports it:

| component | J/token | share |
|---|---|---|
| digital_sram | 2.2872e-04 | 69.8% |
| digital_mac | 4.5382e-05 | 13.9% |
| serdes | 3.1457e-05 | 9.6% |
| controller | 1.3462e-05 | 4.1% |
| adc | 5.1905e-06 | 1.6% |
| crossbar | 2.1497e-06 | 0.7% |
| tia | 1.0393e-06 | 0.3% |
| dac | 1.2976e-07 | 0.03% |
| **total** | **3.2753e-04** | |

**Read that table carefully: the entire analog subsystem is 2.6% of the energy.** The
hybrid's cost is dominated by reading attention weights out of NVM digitally (69.8%,
which is `digital_sram` — the readout plus the KV cache) and by the attention score
MACs (13.9%). This is the single most important structural finding of A1, and it is
what makes ADR-006's "attention digital" choice an *accuracy* decision rather than an
energy one.

`docs/dataflow.md` expands this hop-by-hop for the same row.

---

## 5. The analog/digital partition, and why

```
                              ANALOG                    DIGITAL
    ┌────────────────────────────────────────┐  ┌──────────────────────────────┐
    │  y[n] = Σ_k x[k] · G[k,n]             │  │  softmax, LayerNorm, RoPE    │
    │  (Ohm's law + KCL, one shot)          │  │  SiLU, residual add          │
    │                                        │  │  sampling, KV addressing     │
    │  FFN gate/up/down projections         │  │                              │
    │  (endorsed configuration)             │  │  attention projections       │
    │                                        │  │  LM head                     │
    │  DAC → crossbar → TIA → ADC           │  │  all control flow            │
    └────────────────────────────────────────┘  └──────────────────────────────┘
            2.6% of energy                            97.4% of energy
            per-MAC: 10.25 fJ                         (dominated by NVM/SRAM read)
```

**Why the FFN is analog.** It is 3 of 7 linear projections per layer and 67% of all
parameters (34.6 MB of 51.4 MB per layer for the 1.3B preset). It is a pure dense
matmul with no data-dependent control flow, its inputs are a single vector in decode,
and it is applied identically to every token. That is the ideal case for in-place
compute: maximum weight reuse, zero branching.

**Why attention is digital in the endorsed configuration.** Three reasons, in order
of how well this study supports them:

1. **Accuracy, unmeasured.** Softmax amplifies projection error nonlinearly and the
   error is written into the KV cache, where it persists for the whole sequence.
   Attention's `q_proj`/`k_proj` outputs feed a `max`-subtract then `exp`, so an
   absolute error of ε in a logit becomes a relative error of ~ε in a probability.
   A3 must decide whether 6-bit analog attention survives this. **Untested.**
2. **Addressing dynamism.** The KV cache is written every token and read with a
   data-dependent pattern. A crossbar's advantage is that weights never move; that
   advantage evaporates for data that is rewritten per request.
3. **Energy — and here the model disagrees.** Moving attention analog is *cheaper*
   on energy at every point measured (0.42-0.71x). So reason 3 does **not** support
   the endorsed partition. It is listed as a counter-argument in ADR-006 and must be
   reported as such, not buried.

**Why the non-linear ops are digital, unconditionally.** `exp`, division, and
max-reduction have no passive-circuit realisation that is both accurate and fast.
Every analog CIM paper in the literature (ISAAC, PRIME) does the same. This is not a
Norn decision; it is a property of the arithmetic.

---

## 6. Numbers from the roofline run

### 6.1 Energy per token, batch 1 (all estimates)

| preset | params | Norn hybrid | DRAM-fed (20 pJ/b) | DRAM-fed (5 pJ/b) | SRAM-resident | NVM-digital |
|---|---|---|---|---|---|---|
| tiny-20m | 20.2M | **1.105e-05 J** | 2.124e-03 J | 5.352e-04 J | 2.226e-05 J | 3.488e-05 J |
| gpt2-125m | 123.5M | **9.793e-05 J** | 1.293e-02 J | 3.255e-03 J | 1.306e-04 J | 2.078e-04 J |
| llama-1.3b | 1.364B | **3.275e-04 J** | 1.255e-01 J | 3.157e-02 J | infeasible | 2.096e-03 J |
| llama-7b | 7.241B | **5.933e-04 J** | 5.913e-01 J | 1.488e-01 J | infeasible | 1.042e-02 J |

### 6.2 Batch scaling — where the crossbar stops winning

Energy per token, Norn hybrid versus the NVM-resident digital control (same weight
residency, no analog):

| preset | batch 1 | batch 8 | batch 32 | batch 128 |
|---|---|---|---|---|
| llama-7b | **17.56x** | 4.21x | 2.78x | 2.42x |
| llama-1.3b | **6.40x** | 1.84x | 1.35x | 1.23x |
| gpt2-125m | 2.12x | **0.74x** | **0.59x** | **0.56x** |
| tiny-20m | **3.16x** | 1.16x | **0.94x** | **0.89x** |

Bold = the crossbar is the better choice. The mechanism is ADR/assumption A12: a tile
holds one input vector at a time, so serving B tokens costs B DAC/ADC cycles, while
the digital alternative's weight read is amortised across the batch. **The crossbar's
advantage is a batch-1 advantage.** For batched serving of small models it loses.

### 6.3 Roofline position

Reference machine knee: `100 TFLOP/s ÷ 1 TB/s = 100 FLOP/byte`.

| point | AI (FLOP/byte) | regime |
|---|---|---|
| any preset, batch 1 | 4.0-4.4 | 25x below knee, deeply memory-bound |
| 7B, batch 128, DRAM-fed | 161.3 | the only compute-bound point |
| 7B, batch 1, hybrid | 81.5 | just below knee |
| 1.3B, batch 1, hybrid | 15.6 | deeply memory-bound |

The hybrid raises AI by lowering bytes moved (weights never leave the array) rather
than by adding FLOPs — which is the correct way to move a memory-bound workload, and
the reason the 7B hybrid at batch 1 reaches AI = 81.5 while the DRAM machine at the
same point sits at 4.2.

### 6.4 Machine size

| preset | chips | total die area | of which ADC | weight capacity used |
|---|---|---|---|---|
| tiny-20m | 1 | 211 mm² | 205 mm² (97%) | 10.1 MB of 52.4 MB |
| gpt2-125m | 2 | 422 mm² | 410 mm² (97%) | 61.8 MB of 104.9 MB |
| llama-1.3b | 14 | 2,952 mm² | 2,867 mm² (97%) | 682 MB of 734 MB |
| llama-7b | 70 | 14,759 mm² | 14,336 mm² (97%) | 3.62 GB of 3.67 GB |

---

## 7. What this architecture is not

- Not a floorplan: pads, clocking, the NoC crossbar, SRAM macros and power delivery are
  not in the 210.8 mm².
- Not thermally feasible as drawn: 204,800 converters at 5 mW each is 1.02 kW per chip.
  **That is not a typo and it is the fatal number in this document.** It is why the
  ADC bank is flagged as the top blocking unknown (`docs/limitations.md` L3) and why
  `docs/roadmap.md` phase 4 exists.
- Not validated for accuracy: no device data, no variation corners, no thermal
  coupling. See `docs/limitations.md`.
- Not a latency prediction: 5.80 µs/token for the 1.3B model is a roofline lower
  bound with perfect overlap, no stalls, no queueing.
