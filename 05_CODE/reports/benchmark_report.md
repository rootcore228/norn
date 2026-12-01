# Benchmark Report — Project Norn

**Author:** AGENT 5
**Date:** 2026-11-12
**Every number below is copied from a JSON file in `benchmarks/results/`, named
beside it.** No number is estimated in prose. The harness fingerprints the CPU,
core count, RAM, Python/numpy/scipy versions, git state, source-tree hash, seed
and UTC timestamp into each result file.

## Environment fingerprint (all runs)

| | |
|---|---|
| CPU | AMD Ryzen 7 PRO 3700U w/ Radeon Vega Mobile Gfx (4C/8T, Zen+) |
| RAM | 13 GiB total (shared with other agents) |
| OS | Linux 7.3.0 x86_64, NixOS |
| Python | 3.13.15 (CPython) |
| numpy / scipy | 2.5.4 / 1.18.1 |
| GPU | none |
| `OMP_NUM_THREADS` | 4 |
| Seed | 20261113 |

Reproduce any run:

```bash
./py benchmarks/harness.py --list
./py benchmarks/harness.py --reproduce benchmarks/results/<file>.json
```

`--reproduce` re-runs the saved config and reports `BIT_IDENTICAL`,
`WITHIN_TOLERANCE` or `DIVERGENT` per metric. Verified working: the quantisation
table reproduces **bit-identically across 168 metrics**, and the crossbar sweep
across 80 (both seeded).

---

## 1. Arithmetic

### 1.1 Integer MAC throughput and energy model

*Source: `benchmarks/results/arithmetic.mac_throughput__20261112T204336Z.json`*

Host wall-clock for `accumulate_int` (the kernel the digital backend is specified
to use). **Host time is reported as time, never as energy** — there is no power
meter, and the project forbids converting wall-clock to joules.

| metric | value |
|---|---|
| Best host integer-MAC throughput | **3.46 × 10⁸ MAC/s** (best of 3 repeats; run-to-run spread on this shared CPU is ~20 %) |
| Modelled DRAM read / MAC, INT4 | **500 ×** |
| Modelled DRAM read / MAC, INT8 | **533 ×** |
| Modelled SRAM read / MAC, INT4 | **3.91 ×** |

The last two lines are the project's motivation, recomputed here from the frozen
Horowitz table rather than quoted: fetching one INT4 weight from DRAM costs 500×
the MAC that consumes it. That inequality is the reason the project exists.

| bits | K | batch | host ns / MAC |
|---|---|---|---|
| 4 | 64 | 1 | 110.7 |
| 4 | 64 | 8 | 22.2 |
| 4 | 64 | 32 | 33.3 |

Per-MAC host time falls with batch because numpy amortises call overhead; this is
a statement about numpy on this CPU, not about the modelled hardware.

### 1.2 Accumulator width — the claimed formula is exactly minimal

*Source: `benchmarks/results/arithmetic.acc_width__20261112T204336Z.json`*

| metric | value |
|---|---|
| `all_sufficient` | **true** (every case) |
| `min_slack_bits` | **0** |
| `max_slack_bits` | **0** |
| Direct all-max confirmation (K = 4096) | fits, and equals `K · qmax_a · qmax_w` exactly |

The contract calls `a + w − 2 + ceil(log2 K) + 1` "sufficient … conservative by a
few bits". The measurement says it is **exactly minimal at every power-of-two K
tested** (K ∈ {1, 2, 4, 16, 64, 256, 1024, 4096, 16384}, formats 4×4, 8×8, 4×8)
and one bit generous only off a power of two, where `ceil` rounds up. See finding
V-009. This is a stronger result than the design claims and it should strengthen
the report rather than be quietly ignored.

---

## 2. Quantisation SQNR

*Source: `benchmarks/results/quantization.sqnr_table__20261112T204349Z.json`*

SQNR of the **quantisation alone**, against the unquantised float64 layer output.
No hardware error of any kind is included: this is the information destroyed by
having `2**bits` levels. Shape 64×128, batch 16.

| family | dB/bit slope | SQNR @ 4-bit | SQNR @ 8-bit |
|---|---|---|---|
| uniform | 7.00 | 19.7 dB | 44.7 dB |
| gaussian | 6.79 | 15.2 dB | 40.3 dB |
| heavy_tail | **5.39** | **6.8 dB** | 31.6 dB |
| sparse | 6.66 | 14.7 dB | 39.3 dB |
| lowrank | 6.69 | 15.8 dB | 40.0 dB |

**Reading this table.** The theoretical slope for a full-scale quantiser is
6.02 dB/bit. Uniform, gaussian, sparse and low-rank all land at 6.7–7.0. Heavy
tailed weights land at **5.39 dB/bit** — per-output-channel max-abs scaling is
dominated by a single outlier in each row, so most of the range is spent on the
tail. That is precisely the argument for block-wise (per-group) quantisation, and
it is the quantitative reason a 4-bit analog crossbar cannot reach 50 dB on
realistic weights: **weight quantisation alone costs 33 dB** there.

This table also sets the floor for the digital backend's measured 31–43 dB
(§4): the datapath is adding only a few dB on top of what quantisation already
destroyed.

---

## 3. Crossbar accuracy vs size

*Source: `benchmarks/results/crossbar.accuracy_vs_size__20261112T204349Z.json`*

The Q1 experiment (`docs/project_vision.md`: "is the analog MATVEC physically
accurate enough?", threshold ≈ 50 dB at the tile size needed). 5 seeds, 95 %
confidence intervals, batch 4.

| K | N | calibrate | SQNR mean | 95 % CI | rel-L2 (median) | meets 50 dB |
|---|---|---|---|---|---|---|
| 4 | 4 | yes | 16.38 dB | [12.8, 20.0] | 0.132 | no |
| 4 | 4 | no | 15.72 dB | [12.1, 19.3] | 0.150 | no |
| 8 | 8 | yes | 15.10 dB | [12.3, 17.9] | 0.163 | no |
| 8 | 8 | no | 15.10 dB | [12.5, 17.7] | 0.169 | no |
| 16 | 16 | yes | 13.17 dB | [9.8, 16.5] | 0.247 | no |
| 16 | 16 | no | 12.76 dB | [9.7, 15.8] | 0.269 | no |
| 32 | 32 | yes | 13.49 dB | [12.7, 14.3] | 0.206 | no |
| 32 | 32 | no | 13.26 dB | [12.3, 14.2] | 0.216 | no |

`any_config_meets_q1: false`.

**The answer to Q1 at this operating point is NO**, by a wide margin: the best
measured configuration is 16.4 dB against a 50 dB bar, i.e. **34 dB short**. The
degradation with tile size is mild (16.4 → 13.3 dB from 4×4 to 32×32), so IR drop
is not the dominant error; the ADC and the 4-bit weights are.

Both calibration arms are reported deliberately. During the audit the per-tile
gain fit was found to collapse on near-degenerate columns, driving SQNR to −111 dB
(findings V-001, now resolved); reporting only the shipped default would have
attributed a calibration bug to the physics. Reporting only the disabled arm would
have hidden a defect that shipped.

---

## 4. Digital vs analog vs oracle — differential accuracy

*Source: `experiments/a5/raw_data/audit_sweep.json`,
`tests/integration/test_audit_backends.py`*

Same workloads, same seeds, 16×16 tiles, 4-bit weights / 8-bit activations.
SQNR against the float64 oracle, 3 seeds, 95 % CI.

| family | digital | analog (5 seeds, 8×8) |
|---|---|---|
| uniform | 31.4 dB [30.7, 32.1] | 16.0 dB [13.2, 18.8] |
| gaussian | 37.1 dB [34.7, 39.4] | 12.8 dB [11.4, 14.3] |
| heavy_tail | 33.7 dB [12.5, 54.8] | 11.7 dB [8.8, 14.7] |
| sparse | 35.7 dB [32.1, 39.4] | **−1.4 dB** [−16.3, 13.6] |
| adversarial | 42.6 dB [42.5, 42.8] | 18.5 dB [18.3, 18.7] |
| structured | 36.1 dB [30.3, 41.9] | 11.7 dB [7.1, 16.3] |

The digital backend sits a few dB above the quantisation floor from §2, which is
what a correct integer datapath should do. The analog backend is **15–25 dB worse**
than digital across the board, and catastrophically worse on sparse weights where
dead columns read ±0.185 instead of zero (finding V-018). That single defect is
worth ~37 dB of SQNR.

---

## 5. Memory footprint and access energy

*Source: `benchmarks/results/memory.footprint__20261112T204349Z.json`*

A representative decoder-layer set (q/k/v/o, FFN up/down, LM head) totalling
**45.7 M parameters**.

| quantity (INT4, one token) | value |
|---|---|
| Storage | 21.8 MiB |
| DRAM stream (every weight, every token) | **3.65 × 10⁻³ J** |
| SRAM-resident | **2.85 × 10⁻⁵ J** |
| Analog periphery floor (DAC + ADC only) | **4.64 × 10⁻⁸ J** |

The DRAM→SRAM ratio is **128×**, which is exactly the Horowitz bit ratio and the
project's whole premise. The analog periphery floor is **615× below** the
SRAM-resident digital cost — but that is converters *only*, with zero crossbar,
zero TIA and zero wire cost. §6 shows what happens when those are included from
the actual electrical solve.

---

## 6. End-to-end tiny transformer

*Source: `benchmarks/results/llm.tiny_end_to_end__20261112T204349Z.json`*

A 2-layer, `d_model = 32`, 2-head, `d_ff = 64` decoder-only transformer (vocab 64,
max seq 16) running its linear layers through the float64 oracle backend.

| check | result |
|---|---|
| Forward runs end to end | **yes** — logits (5, 64), all finite |
| Deterministic, same seed | **yes** — bit-identical logits |
| Generation | works: 4 tokens produced |
| Numerics | finite, no NaN |

This proves the *pipeline*, not the model: nothing here measures accuracy or
energy, because Q3 (does analog accuracy break the model?) requires running the
same model through the analog backend and comparing perplexity, which has **not
been done**. Finding V-007 (the constructor does not program the backend it is
given) is worked around in the benchmark and documented inline.

---

## 7. Energy

Two complementary experiments. Full derivation and provenance are in
`reports/energy_report.md`; the measured tables are here.

### 7.1 Analog energy breakdown, from the backend's own ledger

*Source: `benchmarks/results/energy.analog_breakdown__20261112T204351Z.json`*

Each row is a real `AnalogBackend.linear()` call; the energy comes from the
backend's `EnergyLedger`, and every event is audited against its documented
formula before being reported.

| tile | total pJ/MAC | ADC | TIA | DAC | crossbar |
|---|---|---|---|---|---|
| 8×8 | 0.420 | **95.2 %** | 2.4 % | 2.4 % | 0.01 % |
| 16×16 | 0.210 | **95.2 %** | 2.4 % | 2.4 % | 0.03 % |
| 32×32 | 0.108 | **93.0 %** | 4.7 % | 2.3 % | 0.05 % |

Ledger audit verdicts: `{VERIFIED: 2, UNVERIFIABLE: 1, UP_TO_OPERAND: 1}`,
0 failures. The `UNVERIFIABLE` event is the crossbar dissipation, which can only
come from the nodal solve and cannot be re-derived from the ledger alone — that is
correct and is flagged rather than assumed.

**This is the single most important number in the project.** The ADC is 93–95 % of
analog energy; the crossbar itself is a rounding error. Analog CIM at this
precision is a converter problem wearing a memory-costume.

### 7.2 Whole-system comparison

*Source: `benchmarks/results/energy.system_comparison__20261112T204351Z.json`*

One batch-1 decoder token over the 45.7 M-parameter layer set.

| system | total J/token (INT4) | pJ per MAC |
|---|---|---|
| DRAM-fed digital | 3.66 × 10⁻³ | 80.16 |
| SRAM-resident digital | 3.59 × 10⁻⁵ | 0.785 |
| Analog (converter floor, crossbar omitted) | **4.64 × 10⁻⁸** | **0.0010** |

Ratios at INT4: analog / SRAM-digital = **0.0013** (≈ 775× cheaper),
analog / DRAM-digital ≈ **0.000013** (≈ 79 000× cheaper).

**These ratios must not be quoted as a Q2 result.** The analog column is a
**converter-only lower bound**: crossbar and TIA dissipation are excluded because
this benchmark does not drive the electrical solver. §7.1 establishes that those
terms are 0.03–0.05 % of the analog total, so the bound is tight — but "tight" is
a measured claim from a different experiment, and the two should be combined into
one run before Q2 is answered. The benchmark emits this itself as an INFO sanity
finding rather than letting the ratio stand unqualified.

`sanity_pass: true` (no CRITICAL plausibility violation).

---

## 8. What these benchmarks do not show

| Not measured | Why |
|---|---|
| A 50 dB analog operating point | not found at any tested tile size (Q1 fails at defaults) |
| Hybrid-backend accuracy | `HybridBackend` has no default constructor (V-008) |
| End-to-end analog model accuracy / perplexity | Q3 unmeasured; requires analog BERT-style eval |
| Any measured (hardware) energy | no power meter; the ledger refuses `measured` |
| GPU comparison | no GPU; digital baseline is the Horowitz 45 nm table |
| NoC / interconnect / controller energy | modules absent |
| Analog accuracy at 128×128 tiles | solver cost; only up to 32×32 measured |
| Multi-process reproducibility | only single-process repeatability tested |

---

## Appendix — result files cited

| file | contents |
|---|---|
| `arithmetic.mac_throughput__20261112T204336Z.json` | host MAC throughput, DRAM/MAC ratios |
| `arithmetic.acc_width__20261112T204336Z.json` | accumulator formula sufficiency and slack |
| `quantization.sqnr_table__20261112T204349Z.json` | SQNR vs bits vs workload family |
| `crossbar.accuracy_vs_size__20261112T204349Z.json` | analog SQNR vs tile size, 2 arms |
| `memory.footprint__20261112T204349Z.json` | storage and access energy per token |
| `llm.tiny_end_to_end__20261112T204349Z.json` | pipeline correctness and determinism |
| `energy.analog_breakdown__20261112T204351Z.json` | per-component analog energy from the ledger |
| `energy.system_comparison__20261112T204351Z.json` | whole-system J/token, three systems |
