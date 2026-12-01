# A2 — Digital CIM Path: Report Section

Every number below is pasted from a file in `experiments/a2/raw_data/`. All
latency figures are **modelled** from a cycle model at a stated clock. All energy
figures are `estimated` from the Horowitz ISSCC-2014 45 nm table via
`EnergyLedger`; Norn has no power meter and labels nothing `measured`.

---

## Findings addressed

### P-002 (MEDIUM) — digital energy ledger notes were not auditable — **FIXED**

An energy ledger whose entries cannot be recomputed is a list of plausible
numbers. A5's traceability audit inverts each event through the documented
per-unit formula and requires the note to pin down exactly one interpretation.
The original notes named the operation but not its operands, so
`2.048e-08 J` was consistent with `sram_read(bits=2, n=65536)`,
`bits=4, n=32768` or `bits=8, n=16384` alike. A literal f-string bug also left the
note reading `"1 tile bytes"`.

Fix: `norn/digital/energy_note.py` provides `mac_note`, `sram_note`, `dram_note`,
`requant_note` and `quant_note`, all emitting the project-wide
`<formula>(<operand>=<value>, ...)` convention, and every `ledger.add` call site in
`simulator/digital/` and `norn/digital/` now uses them. Example before/after:

| component/operation | value | note before | note after |
|---|---|---|---|
| `digital_sram/weight_read` | 2.048e-08 J | `'l: 1 tile bytes from on-chip SRAM'` | `layer l: sram_read(n_bits=131072, width=8b, n_codes=16384)` |
| `digital_sram/activation_read` | 1.600e-10 J | `'l: activation codes'` | `layer l: sram_read(n_bits=1024, width=8b, n_codes=128)` |
| `controller/requant` | 6.400e-12 J | `'l: integer requant per output'` | `layer l: int32_add(count=64, acc_bits=32b, out_bits=8b, operation=requant)` |

**No energy value changed.** The three values above are bit-identical to the ones
the finding quoted, and all 60 sweep rows and all 25 streaming rows regenerate
unchanged — as they must, because the finding asked for note changes, not
arithmetic changes. `tests/unit/test_digital_energy_note.py` (16 tests) asserts
the convention, asserts the audit classifies every event `VERIFIED` with
`n_matches == 1`, independently recomputes each joule value from its own note
using `norn.core.energy` (not the audit's rules), and pins the three P-002 values
so a future "fix" cannot alter arithmetic behind a better note.

`tests/integration/test_audit_digital.py::test_digital_energy_events_are_traceable`
went from failing to passing.

---

## The digital path is a hardware model

The digital CIM is the honest competitor to the analog crossbar, and the exactness
reference for it. `DigitalBackend.linear` performs, in this order:

1. **activation quantisation** — RNE + saturation to INT8/INT4, per-token or
   per-tensor scale (rounding point 1);
2. **tiled integer accumulation** — the layer's `(N, K)` weights transposed and
   split into `rows × cols` tiles at prepare time, `int8 × int8` into a modelled
   `acc_bits` accumulator, with a per-lane **overflow mask** (no rounding);
3. **requantisation** — one int32 multiply plus a rounding right shift per output
   value (rounding point 2);
4. **dequantisation** at the boundary, bias added in float64.

Timing is `total_cycles / clock_hz`. Host wall-clock is recorded separately as
`simulation_seconds` and never reported as hardware latency.

---

## Accumulator width: a derived bound, not a guess

For K-term dot products of `a`-bit and `w`-bit symmetric codes:

```
B ≥ a + w − 2 + ceil(log₂ K) + 1
```

(`norn.digital.mac.bits_needed`; derived in `docs/digital_cim.md` §3.1, and the
worst-case magnitude `K·qa·qw` is proven to fit for every K tested).

| format | K=256 | K=1024 | K=4096 | K=32768 | INT32 headroom at K=4096 |
|---|---|---|---|---|---|
| INT4 × INT4 | 15 | 17 | 19 | 22 | 13 bits |
| INT8 × INT4 | 19 | 21 | 23 | 26 | 9 bits |
| INT8 × INT8 | 23 | 25 | 27 | 30 | 5 bits |

INT32 is the design point and it is **not** universal: INT8×INT8 at K = 2²⁰ needs
35 bits, and that case genuinely overflows. The model detects it, reports the
overflow fraction and saturates; it does not wrap, and it does not silently
accumulate in int64 and call that the hardware.

Tiling *reduces* the required width, because the accumulator only sees `rows`
terms: a 128-row INT8 tile needs **22 bits** where the full K=4096 layer needs 27.
`TileConfig.validate` refuses any design whose accumulator is narrower than the
bound, so an unsafe configuration cannot be built by accident.

---

## Accuracy: measured against the float64 oracle

60-cell sweep (`digital_sweep`), batch 8, row-normalised weights, all tiles and
K ∈ {256, 768, 1000, 1024, 4096}, 128×128 tiles unless stated.

| format | weight scale | SQNR range | median | cosine |
|---|---|---|---|---|
| INT8 | per-tensor | 35.27 – 36.08 dB | 35.65 dB | ≥ 0.9998 |
| INT8 | **per-channel** | **36.42 – 37.22 dB** | **36.74 dB** | ≥ 0.99989 |
| INT4 | per-tensor | 10.06 – 10.86 dB | 10.39 dB | ≥ 0.958 |
| INT4 | **per-channel** | **11.20 – 12.07 dB** | **11.58 dB** | ≥ 0.966 |

Per-channel weight scales are worth **+1.1 dB at both widths** and cost 768 scale
registers, which is why they are the hardware default.

**Exactness, not tolerance.** With the output format disabled the datapath equals
`exact_int_linear` **bit-for-bit** (`assert_array_equal`), and accumulation is
order-invariant: shuffling K, or using tile sizes 1/7/32/256, gives the identical
integer accumulator. A float accumulator does not have this property.

Distribution matters and one number would be dishonest:

| weights | INT8 SQNR | INT4 SQNR |
|---|---|---|
| orthonormal rows | 36.6 – 37.3 dB | 11.5 – 12.0 dB |
| Student-t(3) rows | 31.6 – 32.5 dB | 7.4 – 8.0 dB |

### What buys accuracy back at INT4

Weight SQNR, 512×1024, INT4:

| weight profile | per-tensor | per-channel | MSE calib | group-128 | group-32 |
|---|---|---|---|---|---|
| Gaussian | 14.27 | 16.97 | 19.02 | 18.63 | 20.26 |
| Student-t(3) | 2.31 | 8.32 | 10.96 | 13.11 | 16.86 |
| K-varying | 10.16 | 13.13 | 14.63 | 17.88 | 20.23 |
| 1 % outliers @12σ | 3.75 | 5.60 | 7.92 | 10.69 | **15.67** |

End-to-end through a whole linear layer, group-32 scales are worth **+1.55 dB**
(Gaussian), **+3.93 dB** (K-varying) and **+8.86 dB** (1 % outliers) at INT4.
MSE calibration is worth **+2.1 to +2.6 dB** of weight SQNR for free.

Per-token activation scales are not optional when a token is loud
(SQNR on the *other* tokens, 8×1024):

| outlier | INT8 per-token | INT8 per-tensor | INT4 per-token | INT4 per-tensor |
|---|---|---|---|---|
| ×1 | 42.4 dB | 41.2 dB | 17.2 dB | 15.9 dB |
| ×20 | 42.4 dB | 16.2 dB | 17.2 dB | 0.0 dB |
| ×50 | 42.4 dB | 8.3 dB | 17.2 dB | 0.0 dB |

**INT4's limit is the activation quantiser**, not the weights: a max-abs INT4
activation scale over Gaussian data is a step of ~0.86σ, which bounds layer SQNR
near 17 dB no matter how good the weight scales are.

### Requantisation is a real constraint, and it costs almost nothing

The Jacob et al. int32-multiplier scheme (31-bit mantissa + rounding right shift)
was compared with a float requantiser on the same accumulators, over 40
configurations spanning 12–30-bit accumulators, ratios 1e-5…0.02, and INT4/INT8
outputs:

- maximum difference: **1 LSB**
- fraction of codes differing: **≤ 0.84 %**
- fraction differing by **more than 1 LSB: exactly 0**

So the integer unit is defensible. The *output format* costs more than the
arithmetic: at INT8, quantising the layer output to INT8 costs **2.2 dB**
(39.31 → 37.12 dB); at INT4 it costs **0.01 dB** (13.96 → 13.95 dB), because the
weight quantiser is far coarser.

---

## Energy: the weight-movement term is the whole story

A 7-layer transformer block (768-wide attention, 3072-wide MLP), batch 1,
128×128 tiles, 1 GHz, 4 PEs. Identical tiles, MACs, requantiser and clock in both
columns; **only weight residency differs**:

| | SRAM-resident | DRAM-streamed | ratio |
|---|---|---|---|
| INT4 | 20.17 µJ | 769.24 µJ | **38.1×** |
| INT8 | 39.20 µJ | 1537.35 µJ | **39.2×** |

Per 768×768 INT8 layer: **2.45 µJ resident / 4.16 pJ per MAC** versus
**96.09 µJ streamed / 162.9 pJ per MAC**. That 39× gap is the budget an analog
crossbar must beat.

**The uncomfortable result:** *within* the SRAM-resident column, at batch 1, the
ledger splits as

| component | energy | share |
|---|---|---|
| SRAM weight read | 2214.7 nJ | **90.4 %** |
| MAC | 177.0 nJ | 7.2 % |
| requant | 59.1 nJ | 2.4 % |

A batch-1 weight-stationary digital accelerator is **SRAM-bandwidth-bound, not
MAC-bound** — each weight is used once, so the array pays a full SRAM read per MAC.
This is both the strongest argument for analog CIM (a crossbar reads its weights by
Ohm's law with no separate memory access) and the reason batch size dominates the
energy story. **A digital energy model that reports "pJ per MAC × MAC count" will
be wrong by roughly an order of magnitude at decode batch sizes.**

Energy per useful MAC across the sweep: **0.411 pJ (INT4)**, **0.789 pJ (INT8)** at
batch 8. INT4 is 1.9× cheaper, less than the 2.7× ratio of the technology table
because the SRAM and requant terms do not shrink with weight width.

---

## Tiling and latency

Real transformer layers are **128-divisible and tile perfectly** — the opposite of
what one expects:

| layer shape (N × K) | tiling efficiency | wasted MACs |
|---|---|---|
| 768 × 768, 3072 × 768, 11008 × 4096, 151936 × 4096 | 1.00000 | 0 |
| 50000 × 4096 | 0.99904 | 196,608 |
| 768 × 1000 | 0.97656 | 18,432 |
| 3000 × 768 | 0.97656 | 55,296 |
| 1000 × 1000 | 0.95367 | 48,576 |

So padding is *not* a strong argument for any tile size in a large model.
**Latency is.** For N=768, INT8, batch 1, 1 GHz, 4 PEs — efficiency 1.0 at every
tile size, so the entire difference is systolic fill/drain:

| tile | K=768 | K=4096 |
|---|---|---|
| 32 × 32 | 47.52 µs | 253.44 µs |
| 64 × 64 | 23.40 µs | 124.80 µs |
| **128 × 128** | **11.61 µs** | **61.92 µs** |
Bigger tiles are strictly better for latency at fixed efficiency, bounded by SRAM
bandwidth, accumulator width, and — in the analog case — wire IR drop, which is
exactly where the two paths diverge.

### Bit-serial encoding

A 4-bit weight serialised one bit per pass (no multiplier at all, conditional
add/subtract) is **bit-identical** in result and takes 18,432 cycles versus 6,336
for the parallel multiplier on a 256×256 INT4 layer. Compute cycles scale exactly
×4; total cycles grow ×2.9 because the weight load shrinks and requant is
unchanged. You buy multiplier area with latency, and the latency penalty is less
than the pass count alone.

---

## Take-aways for the hybrid comparison

1. **The number an analog crossbar must beat is 38–39×** the SRAM-resident digital
   energy, not the MAC energy. Weight-stationary digital already avoids DRAM; the
   analog advantage must come from eliminating the *SRAM read per MAC*, not the
   multiply.
2. **At batch 1 that SRAM read is 90 % of the digital energy.** This is the single
   most favourable framing for analog CIM in the whole study, and it should be
   stated as such — with the caveat that at large batch the digital path amortises
   the read and the MAC term returns.
3. **INT8 is the honest digital baseline** (36.7 dB, cosine 0.9999). INT4 at
   11.6 dB per-channel is not usable for accuracy-sensitive layers unless block
   scales are adopted (+8.9 dB on outlier-heavy weights), and INT4's limit is the
   *activation* quantiser, which is a problem analog CIM shares.
4. **Latency should be compared as cycles per useful MAC**, not wall-clock; the
   two paths have different critical paths (SRAM bandwidth for digital, IR drop and
   ADC settling for analog) and only a cycle budget makes them commensurable.
