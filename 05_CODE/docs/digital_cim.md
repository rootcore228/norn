# The Digital CIM Path (A2)

Status: **COMPLETE** — implementation, 339 passing tests (299 digital + core),
three runnable experiments with saved data, four figures.

This document describes the digital compute-in-memory datapath in Norn: the
integer formats, the tiled MAC array, the accumulator-width analysis, the
requantisation unit, the memory hierarchy and the cycle-level scheduler. Every
number quoted here is a measured output of a script in `experiments/a2/` and the
file it came from is named next to it.

**All latency figures are *modelled*, from a cycle model at a stated clock
frequency. Host wall-clock is reported separately and is never a hardware
number.** All energy figures are `estimated` from the Horowitz ISSCC-2014 45 nm
table via `EnergyLedger`; there is no power meter in this environment and Norn
refuses to label anything `measured`.

---

## 1. Why a digital path exists at all

Norn's hypothesis is that analog in-memory computing wins by *not moving
weights*. To test that hypothesis you need the honest digital competitor, not a
strawman: a weight-stationary integer accelerator with the same tile geometry,
the same accumulator width, a real requantisation unit and a counted memory
hierarchy. Then the comparison is between two hardware designs doing the same
arithmetic on the same data, and the only difference left is physics.

The digital path is also the *accuracy reference* for the analog path: its
integer arithmetic is exact, so any error it shows is attributable to declared
quantisation and nothing else. `tests/numerical/test_digital_accuracy.py` proves
that with bit-exact assertions against the oracle, not tolerances.

---

## 2. Numeric formats

Symmetric affine quantisation, per the frozen contract (§3):

```
qmax   = 2**(b-1) - 1                    # symmetric: -2**(b-1) is unused
scale  = max|x| / qmax                   # per-tensor, or per slice along `axis`
code   = clip(RNE(x / scale), -qmax, qmax)
x_hat  = code * scale
```

Two formats are supported in hardware: **INT8** (`b = 8`, `qmax = 127`) and
**INT4** (`b = 4`, `qmax = 7`). Codes are carried as `int32` in the simulator
(`QuantTensor.codes`) so numpy promotion rules cannot silently change the width;
the modelled width is carried by `QuantSpec.bits` and enforced.

Rounding is **round-to-nearest-even**, once, in `norn.core.fixedpoint.saturate_int`.
RNE is what an IEEE-754 multiplier does for free (one XOR on the LSB), while
round-half-away-from-zero introduces a DC bias whose sign depends on the data
distribution — a measurable loss across 100+ layers. Saturation, never
wraparound: a weight that is 2 % too large must not flip sign.

### 2.1 Calibration strategies

Three strategies are implemented in `norn/digital/quant.py`, and their measured
effect is in `experiments/a2/raw_data/quant_study.json`.

**max-abs** (`QuantCalibration.from_tensor`) is the oracle's rule: the largest
magnitude exactly reaches `qmax`. It is cheap (one reduction) and never clips.

**MSE-search** (`QuantCalibration.from_mse_search`) picks the scale that
minimises reconstruction MSE. Because the quantiser clips, MSE is not monotone
in the scale and the optimum sits below `max|x|/qmax` when the tail is sparse.
Measured INT4 weight SQNR (`quant_study.json`):

| weight profile | max-abs per-channel | MSE per-channel | gain |
|---|---|---|---|
| Gaussian | 16.97 dB | 19.02 dB | +2.1 dB |
| Student-t(3) | 8.32 dB | 10.96 dB | +2.6 dB |
| K-varying magnitude | 13.13 dB | 14.63 dB | +1.5 dB |
| 1 % outliers at 12σ | 5.60 dB | 7.92 dB | +2.3 dB |

The gain is a *variance* reduction, not a max-error reduction: total-layer SQNR
moves less than the weight SQNR because the clipped outliers were carrying much
of the signal. That is why MSE calibration is worth 2 dB at INT4 and about 0.5 dB
at INT8, and why block scales are worth more still.

**Per-group / block-wise** (`quantize_per_group`) is what production INT4
accelerators actually do: one scale per `group_size` contiguous weights along K.
The quantiser's error power is `Δ²/12` with `Δ = 2·max|w_group|/qmax`, so
shrinking the group shrinks the effective dynamic range. It is the single largest
accuracy lever at 4 bits:

| weight profile | per-channel INT4 | group-32 INT4 | gain |
|---|---|---|---|
| Gaussian | 16.97 dB | 20.26 dB | +3.3 dB |
| Student-t(3) | 8.32 dB | 16.86 dB | +8.5 dB |
| K-varying magnitude | 13.13 dB | 20.23 dB | +7.1 dB |
| 1 % outliers at 12σ | 5.60 dB | 15.67 dB | +10.1 dB |

End-to-end through a whole linear layer, the gain is smaller but still large
(`end_to_end_grouped` rows):

| profile | per-channel INT4 | group-32 INT4 | Δ |
|---|---|---|---|
| Gaussian | 18.62 dB | 20.17 dB | +1.55 dB |
| K-varying | 13.62 dB | 17.54 dB | +3.93 dB |
| 1 % outliers | 7.78 dB | 16.64 dB | +8.86 dB |

The cost of grouping is real and is modelled: `K/group_size` scale registers per
output column, and one extra multiply per group after accumulation, which breaks
the "fold one weight scale into the accumulator" trick. That is why block size is
an area/accuracy knob and not a free win. **Grouping is not on the default
datapath** because the frozen `QuantTensor` contract carries one scale per axis;
§8 records this as a known gap.

### 2.2 Activation scales

Activations are quantised per call, with either one scale per tensor or one per
token (row). Per-token is the right default because activation outliers are
localised in a few tokens. Measured on the *quiet* tokens when one token is
scaled up (`quant_study.json`, figure `fig_activation_scales.png`):

| outlier | INT8 per-token | INT8 per-tensor | INT4 per-token | INT4 per-tensor |
|---|---|---|---|---|
| ×1 | 42.4 dB | 41.2 dB | 17.2 dB | 15.9 dB |
| ×20 | 42.4 dB | 16.2 dB | 17.2 dB | 0.0 dB |
| ×50 | 42.4 dB | 8.3 dB | 17.2 dB | 0.0 dB |

A per-tensor scale is *destroyed* by one loud token: it leaves the other tokens
with one or two distinct codes. This is not a marginal effect, which is why
per-token is the default and per-tensor exists only as an ablation.

---

## 3. The MAC array and the accumulator-width analysis

`norn/digital/mac.py` performs integer accumulation and always reports three
things, because a simulator that accumulates in int64 and calls it "the hardware"
hides the one failure mode that matters:

```
values      exact int64 accumulator          (what the arithmetic means)
overflowed  bool mask, per output lane       (what a real chip would have broken on)
saturated   int32, saturating accumulator     (what the datapath actually returns)
```

`mac_array(x_codes, w_codes, acc_bits=32)` is the frozen-contract entry point and
returns the `int32` saturating result; `mac_array_full(...)` returns the
`AccumulatorResult` record. Saturation, not wraparound: wrapping turns a small
overflow into a catastrophic sign flip.

### 3.1 How many accumulator bits are needed

Activation codes satisfy `|x| ≤ qa = 2**(a-1) - 1` and weight codes
`|w| ≤ qw = 2**(w-1) - 1`, so

```
|x·w| ≤ qa·qw < 2**(a-1) · 2**(w-1) = 2**(a+w-2)
```

and a K-term dot product is bounded by

```
|acc| ≤ K · 2**(a+w-2) = 2**(a + w - 2 + ceil(log2 K))
```

A B-bit two's-complement register holds `[-2**(B-1), 2**(B-1)-1]`, so overflow is
**impossible** when

```
B ≥ a + w - 2 + ceil(log2 K) + 1            (signed headroom bit)
```

which is `norn.digital.mac.bits_needed`. The worst-case magnitude it is built from
is `max_abs_accumulator(K, a, w) = K·qa·qw`, and `exact_bits_needed` gives the
minimum width for a *specific* K (`bits(|acc|_max) + 1`), which is never larger and
can be one bit smaller at small K — e.g. K=9 at INT4 needs 10 bits, not the 11 the
closed form gives. **Use the closed form before you know the data (it is a proof),
the exact form when you do.**

Worked values (`experiments/a2/raw_data/accumulator_widths.csv`,
figure `fig_accumulator_bits.png`):

| format | K=256 | K=1024 | K=4096 | K=32768 | INT32 headroom at K=4096 |
|---|---|---|---|---|---|
| INT4 × INT4 | 15 | 17 | 19 | 22 | 13 bits |
| INT8 × INT4 | 19 | 21 | 23 | 26 | 9 bits |
| INT8 × INT8 | 23 | 25 | 27 | 30 | 5 bits |

`acc_bits = 32` is the design point. It is **not** universal: INT8 × INT8 with
`K = 2**20` needs 35 bits and genuinely overflows INT32. `test_int32_overflow_needs_a_large_k`
constructs that case and proves the model flags and saturates it instead of
producing a plausible-looking wrong answer.

**Tiling helps precision.** The accumulator is per-tile and only ever sees `rows`
terms at a time, so a 128-row INT8 tile needs 22 bits while the full K=4096 layer
would need 27. `TileConfig.validate` refuses a configuration whose accumulator is
narrower than `bits_needed(rows, act_bits, weight_bits)`, so an unsafe design
cannot be built by accident.

### 3.2 Bit-serial ("temporal") encoding

Digital CIMs that store weights in SRAM banks often consume them one or two bits
per pass and accumulate shifted partial products instead of instantiating a full
multiplier. `bit_serial_dot` models that with `group_bits ∈ {1, …, w}` passes.

The arithmetic is **bit-identical** to the parallel multiplier (asserted by
`test_bit_serial_matches_parallel_exactly` over all group sizes and both formats),
so only cost changes:

| group_bits | passes (INT4) | multiplier width | latency multiplier |
|---|---|---|---|
| 1 | 4 | 1 bit — no multiplier, conditional add/sub | 4× compute |
| 2 | 2 | 2 bits | 2× compute |
| 4 | 1 | 4 bits (full) | 1× |

Measured on a 256×256 INT4 layer at 32×32 tiles: parallel 6,336 cycles, bit-serial
(`group_bits=1`) 18,432 cycles. Compute cycles scale exactly ×4; total cycles
grow by ×2.9 because the weight load shrinks and the requant stage is unchanged.
That is the real shape of the trade: **you buy multiplier area with latency, and
the latency penalty is less than the pass count alone.**

---

## 4. Tiling

A Norn linear layer is `y = x @ W.T` with `W : (N, K)` (PyTorch orientation). A
tile stores the **transposed** block `G = W.T : (K, N)`; row `k` is driven by
`x[k]` and column `n` produces `y[n]`. `norn.digital.tiling.prepare_tiles` is the
only place in the codebase that performs that transpose — the contract insists on
one helper because a transposed weight matrix still "works" on square shapes and
produces plausible numbers.

The orientation tests in `tests/unit/test_digital_tiling.py` prove the invariant
directly: `g_codes[r, c] == W_codes[n0+c, k0+r]`, on non-square shapes with known
answers, and `test_tiled_matvec_equals_untiled_matvec_non_square` asserts bit-exact
equality between tiled and untiled accumulation over 9 tile geometries and 10
shapes including primes, `K=1`, `N=1`, and `K=1000`.

Row-tiles (`different k0`, same `n0`) are *partial* sums along K and accumulate
into the same output lanes; column-tiles are disjoint. Getting that wrong silently
returns the last K-block's contribution, which is why `TileMap.run` accumulates
with `+=` and the tests use non-divisible shapes.

### 4.1 Padding waste, measured

Real arrays are square powers of two; transformer shapes are not always divisible
by them. Edge tiles are zero-padded, which is free in silicon (a zero code
contributes zero current) but wastes MAC slots and cycles.
`MapReport.efficiency = useful_macs / padded_macs`.

From `experiments/a2/raw_data/tiling_efficiency.csv` at 128×128 tiles
(figure `fig_tiling_efficiency.png`):

| layer shape (N × K) | tiling efficiency | wasted MACs |
|---|---|---|
| 768 × 768 (q/k/v/o proj) | 1.00000 | 0 |
| 3072 × 768 / 768 × 3072 (MLP) | 1.00000 | 0 |
| 11008 × 4096 (LLaMA MLP up) | 1.00000 | 0 |
| 151936 × 4096 (vocab projection) | 1.00000 | 0 |
| 50000 × 4096 | 0.99904 | 196,608 |
| 768 × 1000 | 0.97656 | 18,432 |
| 3000 × 768 | 0.97656 | 55,296 |
| 1000 × 1000 | 0.95367 | 48,576 |

**The honest finding is that coarse 128×128 tiles tile large transformer layers
perfectly** — every one of LLaMA's projections is 128-divisible. Padding waste
only matters for odd widths (vocabulary projections that are not round numbers,
small models, non-power-of-two head dims) and for small tiles. This is the
opposite of what one might expect, and it means tiling efficiency is *not* a
strong argument for or against a given tile size in a large model — **latency is**.

---

## 5. Requantisation

The accumulator `acc = Σ xq·wq` represents `acc · s_x · s_w`, and the next layer
wants a code at scale `s_y`:

```
yq = round(acc · M),        M = s_x·s_w / s_y
```

A float multiplier is expensive and non-deterministic across platforms, so the
unit implements the Jacob et al. (CVPR 2018, §2.2) fixed-point trick:

```
M  = m0 · 2**-shift,   m0 = round(m · 2**31) ∈ [2**30, 2**31),  shift = 31 - e
yq = saturate( round_shift(acc · m0, shift) )
round_shift(a, n) = (|a| + 2**(n-1)) >> n, sign restored
```

Implementation notes that matter:

* The mantissa can round up to exactly `2**31`; TFLite renormalises by halving and
  incrementing the exponent. A test with `np.nextafter(1.0, 0.0)` covers the case
  where that renormalisation is missing and the multiplier would be silently 2×
  too large.
* `acc · m0` needs 32+n bits. The model multiplies in int64 **and detects
  products that would leave int64 before the multiply**, saturating instead of
  wrapping. A naive `a * m0` there turns one huge accumulator into a small
  negative code.
* Rounding is symmetric on the magnitude, so there is no DC bias (a plain
  arithmetic shift biases toward −∞, and that bias accumulates over 100+ layers).
* `shift < 0` is a left shift, used when `M ≥ 1`. The datapath has a
  bidirectional barrel shifter and no float multiplier.

### 5.1 Measured: integer vs float requantisation

The multiplier's mantissa error is ~1e-9 relative, far below one code step, so the
only observable difference is on values near a rounding tie.
`compare_requant` measures it (`quant_study.json`, `requant` rows; 40
configurations spanning 12–30-bit accumulators, ratios 1e-5…0.02, INT4 and INT8
outputs):

* max LSB difference: **1**
* max fraction of codes differing: **0.84 %**
* fraction off by more than 1 LSB: **0.000000**

So the integer multiplier is not merely "close enough": it is provably within one
code and differs on under 1 % of values, all tie-adjacent. That justifies the
shortcut, and the test asserts the bound rather than noting it.

### 5.2 Output-scale policy (a real hardware constraint)

`s_y` must be a compile-time constant per output channel, because the requantiser
loads one multiplier register per column and never inspects the data. Three
policies, all explicit in `DigitalConfig`:

**analytic** (default) — `s_y[n] = σ · sqrt(Σ_k ŵ[n,k]² · Var(x)) / qmax_y`, from
the dequantised weights and a declared activation variance (1.0 by default, which
is what a LayerNorm output approximately has). `σ = 4` measured best.

**calibrated** — run one batch of real inputs at prepare time and take the observed
max with 5 % headroom. Its quality tracks the calibration set size, and that is a
real property of post-training calibration, not a simulator artifact
(`test_calibrated_output_scale_quality_tracks_calibration_set_size`):

| calibration samples | layer SQNR |
|---|---|
| 8 | 15.6 dB |
| 32 | 24.9 dB |
| 128 | 36.5 dB |
| 512 | 39.8 dB |

**none** — output format disabled; the int32 accumulator is dequantised directly.
This is *not* a hardware configuration. It exists so tests can prove integer
accumulation is bit-exact, separating "did we accumulate correctly" from "did the
output format lose accuracy".

Measured cost of the output format itself, 256×768 orthonormal-weight layer:
INT8 with output quantisation **37.12 dB**, without **39.31 dB** (−2.2 dB).
INT4: **13.95 dB** vs **13.96 dB** (−0.01 dB).
**The output format costs ~2 dB at INT8 and nothing measurable at INT4**, because
at INT4 the weight quantiser is far coarser than the output.

---

## 6. Memory hierarchy

`norn/digital/memory.py` is a counted memory model, not a cache simulator. Two
facts decide the whole design:

| | per bit | per 32-bit word |
|---|---|---|
| SRAM read | 0.156 pJ | 5 pJ |
| DRAM read | 20 pJ | 640 pJ |

One DRAM bit costs ~128 SRAM bits, and one INT4 MAC costs 0.16 pJ — so a weight
fetched from DRAM per MAC makes the MAC energy irrelevant, while a weight resident
on chip costs less than one MAC per *use* only if it is reused. That inequality is
Norn's entire motivation, and it is asserted in `tests/unit/test_core.py`.

The model provides configurable SRAM banks (capacity, word width, ports), a burst-
granular DRAM (bandwidth, latency, 64 B bursts), an address generator with
row-major and bank-interleaved layouts, a `MemoryTrace` recording every access for
energy attribution, and ledger events with `estimated` provenance.

Every ledger note follows `<formula>(<operand>=<value>, ...)` and states the
operand width and count, so the joule value can be re-derived from the note alone
(`norn/digital/energy_note.py`; finding P-002). Example:
`sram_read(n_bits=131072, width=8b, n_codes=16384)` — a reviewer multiplies
`n_bits` by the documented per-bit SRAM cost and gets the recorded energy back.
`tests/unit/test_digital_energy_note.py` enforces the convention and recomputes
every event independently, and A5's `audit_ledger` classifies each one `VERIFIED`
with exactly one interpretation.

Accesses are **striped across banks** by `MemoryHierarchy`, so bank capacity is a
real constraint rather than an arbitrary limit, and `DigitalBackend` grows the
SRAM to hold its programmed weights (reported, not silently corrected — a
weight-stationary design that does not fit its weights is not weight-stationary).

### 6.1 Measured: weight-stationary vs weight-streaming

`experiments/a2/run_streaming_compare.py` runs the *same* layers, tiles, MACs,
requantiser and clock in two residency modes. Only the weight-movement term
differs (`streaming_compare.json`, figure `fig_sram_vs_dram.png`):

| | SRAM-resident | DRAM-streamed | ratio |
|---|---|---|---|
| INT4, 7-layer block | 20.17 µJ | 769.24 µJ | **38.1×** |
| INT8, 7-layer block | 39.20 µJ | 1537.35 µJ | **39.2×** |

Per layer at INT8, 768×768: 2.45 µJ resident vs 96.09 µJ streamed (4.16 vs
162.9 pJ/MAC). **That 39× is the budget an analog crossbar has to beat**, and it
is the number the hybrid comparison should use.

### 6.2 The uncomfortable finding: SRAM read dominates

Inside the SRAM-resident column, the ledger splits as follows for one 768×768 INT8
layer at batch 1:

| component | energy | share |
|---|---|---|
| SRAM read (weight staging) | 2214.7 nJ | **90.4 %** |
| MAC | 177.0 nJ | 7.2 % |
| requant | 59.1 nJ | 2.4 % |

At batch 1 a weight-stationary digital accelerator is **SRAM-bandwidth-bound, not
MAC-bound**: each weight is used once, so the array pays a full SRAM read per MAC.
This is the strongest argument in the project *for* analog CIM — an analog
crossbar reads its weights by Ohm's law with no separate memory access at all —
and it is also the reason batch size matters so much. At batch 32 the same weight
read is amortised over 32 MACs and the MAC term takes over.

**This is why the digital path cannot be modelled as "pJ per MAC" and a constant
multiplied by MAC count.** Any report that does that will be wrong by ~10× at
decode batch sizes.

---

## 7. Scheduler and cycle model

`norn/digital/scheduler.py` builds a wave plan for a fixed PE array and converts
it to seconds at an explicit clock. The unit of work is one **tile pass**: one
`rows × cols` tile applied to one activation vector, repeated over
`ceil(weight_bits/group_bits)` bit-serial passes.

A weight-stationary systolic array of `rows × cols` emits one column vector per
cycle in steady state and needs `rows + cols - 1` cycles to fill its skew, so for
`B` activation vectors:

```
cycles_compute = passes · (rows + cols - 1 + (B - 1))
               = passes · (rows + cols + B - 2)
cycles_load    = tile_weight_bits / sram_bits_per_cycle
cycles_visit   = max(cycles_compute, cycles_load) + B·cols + pipeline_depth
                 (max because double buffering overlaps load with compute)
modelled_latency_s = total_cycles / clock_hz
```

Without double buffering `cycles_visit = cycles_compute + cycles_load + …`.
Tile passes are issued in waves of `n_pes`; a wave takes the max over its PEs
(a job boundary is a barrier, the realistic worst case for layer-sequential
inference). `Scheduler.charge_matvec` is the live per-call price and is asserted to
produce **the same cycles** as the offline `plan` for the same layer — so a
reported latency and a tested latency cannot disagree.

Measured (1 GHz, 4 PEs, INT8, N=768, batch 1) — tiling efficiency is 1.0 for all
three tile sizes, so the entire difference is systolic fill/drain:

| tile | K=768 | K=4096 |
|---|---|---|
| 32 × 32 | 47.52 µs (47,520 cycles) | 253.44 µs (253,440) |
| 64 × 64 | 23.40 µs (23,400) | 124.80 µs (124,800) |
| **128 × 128** | **11.61 µs** (11,610) | **61.92 µs** (61,920) |

**Bigger tiles are strictly better for latency at fixed efficiency**, bounded by
SRAM bandwidth (the load path becomes the limit) and by accumulator width.

---

## 8. Accuracy results

The end-to-end accuracy of `DigitalBackend` against the float64 oracle
(`simulator.mathematical.reference.affine_reference`, imported not
re-implemented), from `experiments/a2/raw_data/digital_sweep.json`. Weights are
row-normalised so `Var(y) = Var(x)` and SQNR is comparable across K. 60 cells:
{INT4, INT8} × {per-tensor, per-channel} × {32², 64², 128²} × K ∈ {256, 768, 1000,
1024, 4096}, batch 8, figure `fig_sqnr_vs_k.png`.

| format | weight scale | SQNR range | median |
|---|---|---|---|
| INT8 | per-tensor | 35.27 – 36.08 dB | 35.65 dB |
| INT8 | per-channel | 36.42 – 37.22 dB | **36.74 dB** |
| INT4 | per-tensor | 10.06 – 10.86 dB | 10.39 dB |
| INT4 | per-channel | 11.20 – 12.07 dB | **11.58 dB** |

Per-channel is worth **+1.1 dB at both widths** and is free in area at 768
outputs (768 scale registers), which is why it is the default.

Theoretical context: a symmetric quantiser whose range is set by `max|x|` gives
`6.02·b − 4.35 dB` for Gaussian data, so ~44 dB at INT8 and ~20 dB at INT4. A
layer's SQNR combines the two sources as `1/SQNR_total ≈ 1/SQNR_w + 1/SQNR_a`, so
two 42 dB sources give ~39 dB. Measured 36.7 dB at INT8 is that number minus the
output format (~2 dB), which closes the accounting.

INT4 lands at 11.6 dB rather than 20 dB because **the activation quantiser is the
coarser of the two** for Gaussian activations: a max-abs INT4 activation scale (6σ
range over 7 levels) is a step of ~0.86σ, and the resulting SQNR is bounded near
17 dB before it even enters the layer. Grouped weights recover up to +8.9 dB on
the weight side (§2.1) but cannot fix the activation side.

### 8.1 Distribution sensitivity, honestly stated

The accuracy depends strongly on the weight distribution, and one number would be
dishonest. From `tests/numerical/test_digital_accuracy.py` (bounds asserted
there):

| weights | INT8 SQNR | INT8 cosine | INT4 SQNR | INT4 cosine |
|---|---|---|---|---|
| orthonormal rows | 36.6–37.3 dB | 0.99989 | 11.5–12.0 dB | 0.966 |
| Student-t(3) rows | 31.6–32.5 dB | 0.99965 | 7.4–8.0 dB | 0.915 |

Heavy tails cost ~5 dB at INT8 and ~4 dB at INT4 under max-abs calibration, which
is exactly the case block scales and MSE search exist for.

### 8.2 Exactness (not tolerance)

With the output format disabled the datapath is `xq @ wq.T` scaled once, and it is
**bit-identical** to `exact_int_linear` — the oracle's independent integer path.
`test_int8_no_output_quantisation_is_bit_exact_against_oracle` and its INT4
counterpart assert `assert_array_equal`, no tolerance. Integer accumulation is
also **order-invariant**: shuffling K gives the same int64 result, and tile sizes
1, 7, 32 and 256 give the same accumulator, asserted in
`test_accumulation_order_is_irrelevant_for_integers`. A float accumulator does not
have this property, which is why the hardware is integer.

---

## 9. Energy results

From the ledger (`digital_sweep.json`), per useful MAC, batch 8, 1 GHz:

| format | pJ / useful MAC | mean energy (K=4096, 768-wide) |
|---|---|---|
| INT4 | 0.411 | 10.27 µJ |
| INT8 | 0.789 | 19.72 µJ |

INT4 is 1.9× cheaper at the MAC, which is close to the 2.7× ratio in the
technology table (0.16 vs 0.46 pJ) reduced by the SRAM and requant terms that do
not shrink with weight width. Energy scales linearly with K and is independent of
tile size at fixed efficiency (the same MACs and the same bits are moved) — which
is why figure `fig_energy_per_mac.png` shows bars that differ by `bits`, not by
tile geometry.

The most useful energy number for a reader is §6.2: **90 % of a batch-1
weight-stationary digital layer's energy is the SRAM read**, not the arithmetic.

---

## 10. Public API

```python
# norn/digital/quant.py
quantize(x, spec: QuantSpec, scale=None) -> QuantTensor
dequantize(qt: QuantTensor) -> NDArray
QuantCalibration.from_tensor(w, bits, axis) -> QuantCalibration
QuantCalibration.from_mse_search(w, bits, axis) -> QuantCalibration
quantize_per_group(x, bits, group_size) -> GroupedQuantTensor
quantize_activations(x, bits, per_token=True) -> QuantTensor

# norn/digital/mac.py
mac_array(x_codes, w_codes, acc_bits=32) -> int32        # frozen contract
mac_array_full(...) -> AccumulatorResult                 # values/overflowed/saturated
bits_needed(k, act_bits, weight_bits) -> int
exact_bits_needed(k, act_bits, weight_bits) -> int
int4_dot / int8_dot / bit_serial_dot / probe_widths

# norn/digital/tiling.py
TileConfig(rows, cols, weight_bits, act_bits, acc_bits, ...)   # frozen, validate()
prepare_tiles(W, cfg) -> list[WeightTile]                      # transposes here
tile_matvec(tile, x_codes) -> int32
tile_layer(W, cfg) -> TileMap
map_linear(W, cfg) / map_shape(n, k, cfg) -> MapReport

# norn/digital/requant.py
multiplier_from_scale(ratio, out_bits) -> RequantMultiplier
round_shift(acc, shift) ; requantize(acc, ratio, out_bits)
requantize_float(acc, ratio, out_bits) ; compare_requant(acc, ratio, out_bits)

# norn/digital/memory.py
SramBank / Dram / MemoryHierarchy / AddressGenerator / MemoryTrace

# norn/digital/energy_note.py
mac_note / sram_note / dram_note / requant_note / quant_note / parse_note

# norn/digital/scheduler.py
LayerJob / PeConfig / Scheduler.plan / Scheduler.charge_matvec / ExecutionPlan

# simulator/digital/backend.py
class DigitalBackend(ComputeBackend)   # prepare / linear / stats / reset_stats
DigitalConfig(...)                     # every design knob, frozen dataclass
```

`DigitalBackend` fills `BackendStats` with real counters: `digital_macs` (useful
MACs), `adc_conversions = dac_conversions = 0` (there is no analog domain, and
reporting a conversion would corrupt every analog-vs-digital comparison), and
`extra` carrying cycles, padded MACs, tiling efficiency, overflow lanes, the
energy split by component, and host `sim_seconds` — kept strictly separate from
`modelled_latency_s`.

---

## 11. Known limitations

1. **Grouped weights are not on the default datapath.** `quantize_per_group` is
   implemented and measured (§2.1), but the frozen `QuantTensor` carries one scale
   per axis, so `DigitalBackend` runs per-channel. Wiring block scales through the
   tiled path needs a contract change owned by the coordinator.
2. **No sparsity.** Zero-skipping MAC arrays are a real digital technique and are
   not modelled; `QuantTensor.zero_point_energy` exists but nothing consumes it.
3. **Cycle model, not RTL.** The systolic fill `rows+cols-1`, the requant stage and
   the pipeline depth are documented modelling choices, not extracted timings.
   Latency should be read as a *relative* comparison across configurations.
4. **No bank conflicts in the cycle model.** `SramBank.words_for` counts word
   crossings and `AddressGenerator` models an interleaved layout, but the
   scheduler does not charge a conflict penalty. Real SRAM contention would raise
   the load cycles.
5. **The output scale is a heuristic.** The analytic policy assumes independent
   unit-variance activations and a Gaussian tail; §5.2 shows calibrated scales
   overtake it with enough data. Both are reported rather than one being hidden.
6. **DRAM is modelled as a simple stream** (bandwidth + burst + latency). No
   refresh, no row-buffer policy, no multiple channels.
7. **Single-die, single-clock.** No DVFS, no clock domains, no NoC.
