# Design Decisions — Norn ADRs

Format: context / options considered / decision / consequences / revisit trigger.
Decisions marked **FROZEN** are also encoded in `docs/COMPONENT_CONTRACT.md` and
`norn/core/contracts.py`; changing one requires the coordinator.

Every quantitative claim below is traceable to
`experiments/a1/raw_data/roofline.json`. Energies are **estimates** — no power meter,
no silicon.

---

## ADR-001 — PyTorch orientation everywhere, transpose only at the tile boundary

**Status.** FROZEN (contract §2).

**Context.** `nn.Linear(in_features=K, out_features=N)` stores `W : (N, K)` and
computes `y = x @ W.T + b`. A crossbar physically computes `sum_k x[k] * G[k,n]`, so
the conductance matrix is `G : (K, N) = W.T`. There are therefore two orientations in
play and every bug in this class of simulator has historically been a silent
transpose.

**Options.**
1. Store `G` as `(K,N)` internally and transpose at every layer boundary.
2. Store `W` as `(N,K)` and transpose inside the tiling helper, once.
3. Keep both and let callers choose.

**Decision.** Option 2. `W` is `(N,K)` everywhere except inside a programmed tile.
Exactly one helper, `norn.digital.tiling.prepare_tiles(W, ...)`, performs the
transpose. No other module may hand-roll it.

**Consequences.** A shape mismatch is caught by the tile helper rather than producing a
transposed-but-plausible result. Cost: `prepare_tiles` is a mandatory hop that is easy
to forget, so every backend must call it.

**Revisit trigger.** Never. This is a correctness invariant, not a performance choice.

---

## ADR-002 — Signed weights are differential (G+ − G−), never negative conductance

**Status.** FROZEN (contract §2).

**Context.** A ReRAM device's conductance is non-negative. Transformer weights are
signed and roughly symmetric about zero.

**Options.**
1. Offset encoding: `G = G_min + (G_max−G_min)·u`, decode `w = (G − G_mid)/scale`.
2. Differential pair: `G+ , G− ≥ 0`, `w ∝ G+ − G−`.
3. Single device per weight with a per-column reference.

**Decision.** Option 2.

**Consequences.**
- Device count and cell area are **exactly 2x** what a naive weight count suggests.
  This is asserted in `test_differential_tiles_cost_exactly_two_times_the_devices`.
- Conduction energy scales with `Σ(G+ + G−)`, so a differential tile dissipates
  roughly twice the *common-mode* current of an offset tile. The
  `TileGeometry.sum_conductance_s` property charges `devices × (g_min + g_max)` for
  exactly this reason.
- Zero is representable exactly (`G+ = G−`), which an offset encoding cannot do
  without trimming. This is why option 1 was rejected: the contract's symmetric
  quantiser relies on an exact zero.
- Option 3 was rejected because it requires a matched reference column per tile, which
  costs the same area as the differential pair but has worse common-mode rejection.

**Revisit trigger.** If a device with a reliable, trimmable mid-scale were available
and area (not energy) became the binding constraint, option 1 halves the array.
Measured area says area *is* the binding constraint (ADR-008), so this should be
revisited if the ADC bank can be shrunk.

---

## ADR-003 — Symmetric affine quantisation, per-output-channel for weights

**Status.** FROZEN (contract §3).

**Context.** `w ≈ scale × code`, `code ∈ [−qmax, +qmax]`, `qmax = 2^(b−1) − 1`.

**Options.**
1. Asymmetric affine (`zero_point ≠ 0`): slightly better use of the representable
   range for skewed distributions.
2. Symmetric affine, per-tensor scale.
3. Symmetric affine, per-output-channel scale for weights.

**Decision.** Option 3.

**Consequences.** Symmetry keeps the differential pair balanced at zero, so no
static column current flows for a zero weight. Per-output-channel scales cost N
fp32 registers per layer instead of one, which at the 7B preset is 4096 × 4 B =
16 KiB per projection — negligible against 3.62 GB of weights. `qmin = −2^(b−1)` is
excluded by the quantiser to preserve symmetry even though two's complement can
represent it.

**Revisit trigger.** If ADC resolution turns out to be the accuracy bottleneck
(plausible: the ADC is 61% of the 7B analog energy), a per-column offset correction
might beat per-channel weight scaling. That is an accuracy question for A3.

---

## ADR-004 — int32 accumulation, exact, with a single requantisation

**Status.** FROZEN (contract §3, §4).

**Context.** A 4-bit × 4-bit product needs 8 bits; summing K = 14336 of them needs
`8 + log2(14336) ≈ 22` bits. Mid-accumulation rounding would be both a numerical and a
hardware complication.

**Options.**
1. int8 accumulator with saturating adds.
2. int32 accumulator, exact, requantise once at the ADC or the digital requant unit.
3. float32 accumulation.

**Decision.** Option 2.

**Consequences.** For the largest K in the study (14336, the 7B preset's `down_proj`
input width) the worst-case accumulator needs 22 bits, so int32 has 10 bits of
headroom and cannot overflow for any preset here. Option 1 was rejected because
saturation would silently distort results in a way that is hard to attribute.
Option 3 was rejected because float accumulation in the current domain is not a thing
the hardware can do — the charge integrates physically.

**Revisit trigger.** If a future preset has K > 2^24 the overflow analysis must be
redone; the assertion lives in A2's `mac.py`.

---

## ADR-005 — SI units internally; presentation units only in reporters

**Status.** FROZEN (contract §1.3).

**Context.** The field mixes pJ/MAC, fJ/conv-step, TOPS/W, GB/s, ns. Converting in
place produces numbers that are dimensionally plausible and wrong.

**Decision.** Volts, amps, siemens, ohms, seconds, joules, watts, farads internally.
`norn/core/units.py` owns the presentation factors. Reporters convert; nothing else
does.

**Documented exception.** `area_mm2` is in mm², not m². Converting die area to m² in
every formula produced unreadable code (`× 1e6` sprinkled through the module) for no
benefit, since mm² is the industry unit for die area. The suffix is in the field name.

**Consequences.** One exception, explicitly named. Every other field name carries its
unit suffix.

**Revisit trigger.** None.

---

## ADR-006 — Analog/digital partition: FFN analog, attention and all non-linear ops digital

**Status.** DECIDED, and **partially contradicted by this study's own numbers**.

**Context.** Which operations go into the crossbar? The project vision commits to
"everything precision-sensitive is digital": softmax, LayerNorm, RoPE, KV addressing,
sampling, residual adds, and attention's control flow. The open question is whether
attention's *projections* — which are pure linear algebra — should also be analog.

**Options.**
1. FFN only analog.
2. FFN + attention projections analog.
3. Everything linear analog, including the LM head.

**Decision.** Option 1 for the endorsed configuration, **but the energy model does not
support it and this is recorded rather than hidden.**

**Consequences — the uncomfortable part.** From `roofline.json`, energy per token:

| preset | batch | hybrid (FFN analog) | full-analog | ratio |
|---|---|---|---|---|
| llama-7b | 1 | 5.933e-04 | 3.644e-04 | **0.61x** |
| llama-7b | 128 | 7.594e-02 | 3.740e-02 | **0.49x** |
| llama-1.3b | 1 | 3.275e-04 | 2.163e-04 | **0.66x** |
| gpt2-125m | 1 | 9.793e-05 | 4.122e-05 | **0.42x** |
| tiny-20m | 1 | 1.105e-05 | 7.828e-06 | **0.71x** |

Moving attention into the array is cheaper on energy at **every** point measured.
The reason is visible in the 7B component breakdown at batch 1: `digital_sram` is
50.6% of the hybrid's total, and it is dominated by the digital NVM readout of the
attention projections and LM head. The crossbar performs that multiply without the
readout.

So keeping attention digital is justified by **precision, KV-cache addressing
dynamism, and the fact that attention weights are per-request-varying in a
multi-tenant deployment** — not by energy. Any report that claims an energy
justification for ADR-006 would be wrong, and this ADR says so.

**Revisit trigger.** If A3's accuracy study shows attention projections tolerate
6-bit weight noise (plausible — attention is more forgiving than the FFN's down
projection), option 2 becomes the right target and the energy case is
0.42-0.71x in its favour. This is the single highest-value open question in the
architecture.

---

## ADR-007 — Tile size: 512 × 512 for the reference system, 128 × 128 for the small one

**Status.** DECIDED, with the tradeoff quantified and the optimum bracketed.

**Context.** Tile height trades ADC count against RC settling. ADC cost per MAC is
`adc_energy / rows`; RC settling is `2.2 · (rows·R) · (rows·C) ∝ rows²`.

**Options.** 64, 128, 256, 512, 1024, 2048 rows; columns set by output width.

**Decision.** 512 rows for the reference system; 128 rows for the laptop-feasible
`SMALL_SYSTEM`.

**Consequences.** The measured tradeoff table (fixed 128 columns, 6-bit ADC, from
`tests/unit/test_architecture.py::test_tile_size_tradeoff`):

| rows | read latency | RC settling | ADC+DAC fJ/MAC | wire+TIA fJ/MAC | **total fJ/MAC** |
|---|---|---|---|---|---|
| 16 | 0.646 ns | 0.006 ns | 200.63 | 4.30 | 204.92 |
| 32 | 0.663 ns | 0.023 ns | 100.62 | 2.34 | 102.96 |
| 64 | 0.730 ns | 0.090 ns | 50.62 | 1.44 | 52.06 |
| 128 | 1.000 ns | 0.360 ns | 25.62 | 1.19 | 26.81 |
| 256 | 2.082 ns | 1.442 ns | 13.12 | 1.65 | 14.78 |
| 512 | 6.407 ns | 5.767 ns | 6.88 | 3.84 | **10.71** |
| 1024 | 23.709 ns | 23.069 ns | 3.75 | 11.89 | **15.64** |
| 2048 | 92.915 ns | 92.275 ns | 2.19 | 42.07 | 44.26 |

**The crossing point is between 512 and 1024 rows.** The analytic minimisation of
`adc_e/rows + k·rows² + m·rows` gives **526.3 rows** with the default constants
(computed by bisection in `test_tile_size_tradeoff`), i.e. the optimum is essentially
exactly the chosen 512. Latency, however, is 17.9x worse at
512 than at 128, so if throughput rather than energy were the objective the answer
would be different.

**Revisit trigger.** If the measured per-junction capacitance is 14 fF rather than the
assumed 1 fF (A2 — that is the physically plausible value from a MIM calculation),
RC settling at 512 rows becomes ~81 ns and the energy optimum moves back below 128
rows. **This is the most likely way for the tile choice to be wrong.**

---

## ADR-008 — ADC resolution: 6 bits

**Status.** DECIDED; and the sweep says this choice barely matters for energy.

**Context.** The Walden FoM makes ADC energy double per bit. 4-6 bits is the usual CIM
range; 8 bits is the "accuracy-safe" choice that everyone suspects is too expensive.

**Options.** 3, 4, 5, 6, 7, 8 bits.

**Decision.** 6 bits.

**Consequences — and a surprise.** Sweeping ADC bits for 7B/batch 1
(`roofline.json` → `sensitivity.rows`):

| ADC bits | Norn total J/token | analog pJ/MAC |
|---|---|---|
| 3 | 3.227e-04 | 0.004 |
| 4 | 3.234e-04 | 0.005 |
| 5 | 3.248e-04 | 0.007 |
| 6 | 3.275e-04 | 0.010 |
| 7 | 3.330e-04 | 0.017 |
| 8 | 3.441e-04 | 0.030 |

Five bits of extra resolution costs **6.6%** of total system energy. The ADC is 61% of
the *analog* term but only 5.9% of the *total*, because the hybrid's digital work
(digital SRAM readout 50.6%, digital MACs 19.1%, SerDes 14.1%) dominates.

**This reverses the usual CIM narrative.** In a pure-analog accelerator the ADC wall
is decisive; in a *hybrid*, the ADC is a rounding error on the total and the right
answer is to spend the bits. Choosing 6 bits was therefore not a precision/energy
tradeoff at all — 8 bits would have cost 5% more. If A3's accuracy study wants 8 bits,
it should take them, and that is a materially useful finding for the roadmap.

**Revisit trigger.** If the digital side is ever optimised down (shared NVM readout,
better SerDes), the ADC share rises and this conclusion inverts. It holds only while
the digital work is the dominant term.

---

## ADR-009 — Single chip first

**Status.** DECIDED.

**Context.** The 7B preset needs 3.62 GB of 4-bit weights. The reference chip holds
52.4 MB, so the 7B model needs **69 chips**; the study's `chips_needed` reports 70
including headroom. The 1.3B model needs 14.

**Options.**
1. Design for one chip holding a small model.
2. Design a multi-chip system from the start.
3. Model multi-chip but validate on one.

**Decision.** Option 3: the endorsed `SMALL_SYSTEM` is one chip and every experiment
in A1 runs there; `DEFAULT_SYSTEM` is 16 chips and is used only for the scaling
arithmetic.

**Consequences.** Single-chip-first keeps the electrical solver, the tiling and the
digital reference all inside this laptop's memory budget (contract §9: <1.5 GiB per
process). The cost is that the multi-chip result (H6) is cost-model only, and the
SerDes term — 14.1% of the 7B hybrid energy at batch 1 — exceeds the 5% efficiency bar
that H6 sets. **Multi-chip is not validated and the model says it currently fails.**

**Revisit trigger.** A working single-chip accuracy result (A3) plus a scheduler that
can co-locate a layer on one chip. Then the SerDes traffic per token drops and H6 can
be re-tested.

---

## ADR-010 — NVM technology: filamentary HfO₂ ReRAM, not PCM or MRAM

**Status.** DECIDED for modelling purposes only. **No device data exists in this repo.**

**Context.** The array needs a two-terminal, back-end-of-line, multi-level
conductance element with a high on/off ratio.

**Options.**
1. Filamentary HfO₂ ReRAM: 2-terminal, BEOL-compatible, 10-100 µS range, ~100:1 ratio,
   prone to drift and stochastic filament formation.
2. PCM (phase-change): better analog linearity and retention, but needs a heater, so
   higher write energy and a front-end thermal budget.
3. MRAM (STT/SOT): fast, durable, but a low on/off ratio (~2-3x) makes multi-level
   analog programming impractical.

**Decision.** Option 1, modelled as `G ∈ [0.1 µS, 10 µS]` with a linear
current-voltage relation and no drift term in the A1 cost model.

**Consequences.** The A1 model takes ReRAM's best case: linear, noiseless, drift-free,
with a 100:1 ratio. Real filamentary ReRAM has nonlinearity, asymmetric
program/erase, and conductance drift over hours — all of which are A3's
`simulator/device_models/reram.py` and none of which is in any number in
`roofline.json`. Option 3 was rejected on the on/off ratio; option 2 on write energy
and thermal budget.

**Revisit trigger.** Any measured device data. If the real on/off ratio is 10:1 rather
than 100:1, the effective weight precision at fixed conductance range drops by ~3.3
bits and the accuracy question (Q3) becomes much harder.

---

## Cross-reference to the contract

| ADR | contract section | executable form |
|---|---|---|
| 001 | §2 orientation | `norn/core/contracts.py::LayerShape.crossbar_shape` |
| 002 | §2 signed weights | `TileGeometry.signed`, `physical_devices` |
| 003 | §3 quantisation | `QuantSpec` |
| 004 | §3 accumulation | `QuantTensor.codes: int32` |
| 005 | §1.3 SI units | `norn/core/units.py` |
| 006 | §0 analog/digital split | `simulator/hybrid/scheduler.py` (A4) |
| 007 | — | `TileGeometry.rows`, `read_latency_s` |
| 008 | — | `TileGeometry.adc_bits` |
| 009 | §9 resource discipline | `SMALL_SYSTEM` vs `DEFAULT_SYSTEM` |
| 010 | §4 device model | `simulator/device_models/reram.py` (A3) |
