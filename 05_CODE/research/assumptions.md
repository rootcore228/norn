# Norn Assumptions Register

Every number the A1 cost model produces depends on the assumptions below. Each is
stated, justified, given a failure mode, and assigned the experiment that would settle
it. The status column uses the contract's vocabulary.

**Nothing in this register is measured on hardware.** There is no power meter in this
environment and no silicon. Every "status: ACCEPTED" means "accepted for the model",
not "verified".

The energy constants (DRAM/SRAM/MAC/ADC/DAC per-operation figures) are **not** repeated
here — they live once, in `norn/core/energy.py`, with their Horowitz/Murmann provenance
in that module's docstring. This register covers the *geometry and architecture* numbers
in `norn/core/architecture.py` and `experiments/a1/run_roofline.py`.

---

## A1 — Column wire resistance is 10 Ω per row segment

**Statement.** Each row-to-row segment of the column metal line is 10 Ω.
(`TileGeometry.r_wire_col_ohm = 10.0`)

**Why needed.** `read_latency_s` needs an RC time constant; without a wire resistance
the settling time is zero and the tile-size tradeoff disappears.

**Derivation.** A minimum-pitch metal line at a 20 nm-class node has a sheet resistance
of order 0.1-0.5 Ω/square. A segment crossing one 20 nm cell pitch with an aspect
ratio of ~5 is ~0.1 nm long in squares... precisely: 20 nm length / (4 nm width) = 5
squares, so 5 × 0.1-0.5 Ω = 0.5-2.5 Ω. **10 Ω is 4-20x pessimistic** and was chosen
deliberately so the RC penalty is not understated.

**How it could be wrong.** A copper BEOL at a modern node is better than this; a
ReRAM array at 20 nm pitch with tungsten lines could be worse. IR-drop studies report
column-line resistances spanning one order of magnitude for the same nominal node.

**Falsifying experiment.** `experiments/a3/` IR-drop sweep: fit the measured
column-current non-linearity to a per-segment R. If the fitted R is below 2 Ω, the RC
term in the latency model is 5x too large and the optimal tile is taller than this
study claims.

**Status.** ASSUMPTION, pessimistic by design.

---

## A2 — Per-junction capacitance is 1 fF

**Statement.** Each device-plus-line junction contributes 1 fF to the column.
(`c_device_f = 1e-15`)

**Why needed.** Same as A1: the second half of the RC constant.

**Derivation.** A 20 nm × 20 nm ReRAM cell has a MIM capacitance of order
`ε₀ε_r A/t`. With HfO₂ (ε_r ≈ 20), A = 400 nm², t = 5 nm:
`8.85e-12 × 20 × 400e-18 / 5e-9 ≈ 14 fF`. So 1 fF is at the **optimistic** end —
good, because it makes the RC penalty smaller and therefore biases *against* our own
argument that large tiles are RC-limited. The wire's own capacitance adds roughly
0.2 fF/µm × 20 nm = negligible per segment.

**How it could be wrong.** If the true value is 14 fF, the RC time constant is 14x
larger and the 512-row tile at the default system becomes 81 ns instead of 5.8 ns.
That would push the optimum tile back down toward 128 rows.

**Falsifying experiment.** `experiments/a3/` transient settle measurement, or an
extracted RC from the layout once one exists.

**Status.** ASSUMPTION, optimistic by design (deliberately unfavourable to Norn's own
conclusion that large tiles win).

---

## A3 — Programmed conductance range is 0.1-10 µS

**Statement.** `g_min = 0.1 µS`, `g_max = 10 µS`, so on/off ratio 100.

**Why needed.** Crossbar conduction energy is `V² × ΣG × t_read`. ΣG enters linearly,
so this constant directly scales the cheapest term in the analog budget.

**Derivation.** Published HfO₂ ReRAM CIM demonstrations span 1-100 µS for the LRS.
The value chosen here is at the **low-conductance** end, because at 100 µS a
512-row column would carry 512 × 100 µS × 0.2 V = 10 mA, which no plausible
column driver or TIA can sink at speed. The 0.1-10 µS decade keeps the worst-case
column current at 1.02 mA (computed in `architecture.py`), which is still large but
arguably designable.

**How it could be wrong.** Low conductance means low current means low SNR against
the ADC's own noise — the precision argument may forbid it. There is a real
conductance/SNR/energy three-way tradeoff that this model flattens into one constant.

**Falsifying experiment.** `experiments/a3/` device sweep over `g_min..g_max`
crossed with ADC noise; the SQNR target of 50 dB (≈8-bit equivalent, per
`docs/project_vision.md` Q1) must be reachable at the chosen conductance.

**Status.** ASSUMPTION, at the low-current end of the published range.

---

## A4 — Read voltage is 0.2 V

**Statement.** Row drivers swing 0.2 V. (`v_read_v = VDD_ANALOG`, from `norn/core/units.py`)

**Why needed.** Sets both the conduction energy (quadratic) and the signal current
(linear).

**Derivation.** Analog CIM keeps the device in its linear, low-field regime; ReRAM
switching thresholds are typically 0.5-2 V and read disturb becomes significant above
~0.3 V. 0.2 V is a conventional read point.

**How it could be wrong.** A lower read voltage reduces conduction energy
quadratically but also reduces signal current linearly, hurting SNR. The 0.2 V choice
is only defensible jointly with A3.

**Falsifying experiment.** Same A3 device sweep; measure read-disturb error rate at
the chosen voltage.

**Status.** ASSUMPTION.

---

## A5 — Feature size 20 nm, cell 12 F², periphery factor 6x

**Statement.** `feature_size_m = 20e-9`, `cell_area_factor_f2 = 12.0`,
`peripheral_overhead = 6.0`.

**Why needed.** Tile and chip area; the area argument is one of the few places a
crossbar can win outright, since area is what sets cost.

**Derivation.** 4F² is the theoretical minimum cell for a crosspoint array but has no
selector and cannot be addressed in a large array without sneak-path errors. 1T1R
costs ~12F² because the transistor dominates. The 6x periphery multiplier covers row
drivers, DACs, TIAs and wiring — but **not** the ADC bank, which is charged separately
(A6) because at scale it dominates.

**How it could be wrong.** 1S1R (selector + resistor) can reach 4-6F² and would
roughly halve cell area. Conversely, the 6x periphery factor is a guess that could be
2x either way.

**Falsifying experiment.** A real floorplan. None exists and none will in this project;
this is the assumption most likely to survive unverified.

**Status.** ASSUMPTION, unverifiable within this project.

---

## A6 — ADC area is 1000 µm² per converter

**Statement.** `adc_area_um2 = 1e3`.

**Why needed.** The single most damaging number in the study. At 512 columns × 400
tiles = 204,800 converters per chip, i.e. **204.8 mm² per chip** and **3276.8 mm²
across the 16-chip reference system** -- **97.1% of total die area** (3276.8 of
3373.4 mm²). Without this term the architecture looks 34x smaller than it is.

**Derivation.** Murmann's ADC survey puts 6-bit SAR converters in the 10²-10³ µm²
range at 28-65 nm. 1000 µm² is the conservative (large) end, appropriate for a
20 nm-class analog design with reference and bias distribution included.

**How it could be wrong.** Time-interleaved or shared-ADC architectures amortise one
converter over several columns, which would cut this by the sharing factor. That is
the single most promising architectural fix and is recorded in `docs/roadmap.md`
phase 4. Conversely, if each column needs its own sampler plus TIA plus
offset-calibration DAC, 1000 µm² may be too small.

**Falsifying experiment.** None within this project. This is flagged as the top
blocking unknown in `docs/limitations.md` L3.

**Status.** ASSUMPTION, and the largest source of uncertainty in the area result.

---

## A7 — ADC power budget 5 mW fixes the sample rate

**Statement.** `adc_power_w = 5e-3`, so `fs = P / (FoM × 2^bits)`.

**Why needed.** The ADC conversion time is a real serial term in the tile read
latency, comparable to RC settling at 128 rows (0.64 ns vs 0.36 ns).

**Derivation.** 5 mW is a mid-range SAR budget. Combined with the Walden FoM
(50 fJ/conv-step) this gives 6.4 GS/s at 6 bits, which is fast; the model is
consequently *not* ADC-throughput-limited at the default tile. If the real converter
is 10x slower, 512-row tiles become latency-bound rather than energy-bound.

**How it could be wrong.** The Walden FoM is an energy-per-conversion figure and says
nothing about achievable *rate* at a given power; using it to derive `fs` assumes the
converter is FoM-limited, which is only true near the technology's speed limit.

**Falsifying experiment.** `experiments/a3/` ADC model with an explicit aperture and
settling model, rather than a FoM-derived rate.

**Status.** ASSUMPTION, and a known weak derivation (flagged in the module docstring).

---

## A8 — Reference accelerator: 50 TMAC/s INT4, 1 TB/s DRAM, 200 MB SRAM

**Statement.** `REFERENCE_ACCELERATOR` in `norn/core/architecture.py`.

**Why needed.** Every digital comparison is against this machine. If it is too weak,
Norn wins by construction.

**Derivation.** 100 INT4 TOPS = 50 TMAC/s is the dense INT4 throughput of a
300 W-class 2023 accelerator. 1 TB/s is HBM2e/HBM3 class. 200 MB on-chip SRAM is
generous for a single die (MI300 has 256 MB across a package) and is chosen to make
the SRAM-resident alternative as strong as possible.

**How it could be wrong.** A 2026 accelerator has more of all three. The roofline knee
`peak_flops / bandwidth = 100 FLOP/byte` moves if either changes; the *classification*
of a workload as memory- or compute-bound is sensitive to it.

**Falsifying experiment.** Re-run with published 2025-2026 part specifications. The
script takes all three as constants, so this is a one-line change.

**Status.** ASSUMPTION, chosen to be unfavourable to Norn.

---

## A9 — DRAM energy is 20 pJ/bit, with a 5 pJ/bit HBM3 sensitivity

**Statement.** `DRAM_J_PER_BIT_CONSERVATIVE = 20e-12`, `DRAM_J_PER_BIT_HBM3 = 5e-12`.

**Why needed.** This one constant sets the entire DRAM-fed baseline. It is the
single most consequential number in the study.

**Derivation.** 20 pJ/bit is Horowitz ISSCC 2014 (45 nm, 2007-era DRAM). Modern HBM3
with a good PHY is quoted at 3-7 pJ/bit at the link. Reporting both brackets the
answer: at 7B/batch 1 the Norn advantage is 996.7x at 20 pJ/bit and 250.8x at
5 pJ/bit. **Both are enormous, so the conclusion is insensitive to this constant for
the DRAM comparison** — which is itself an important robustness result.

**How it could be wrong.** In the *other* direction: if near-memory or 3D-stacked
DRAM puts weights within a few hundred µm, the energy could approach SRAM-like
values and the DRAM baseline would collapse.

**Falsifying experiment.** Measured HBM3 PHY energy on real silicon. Public figures
exist; none measured here.

**Status.** ASSUMPTION, bracketed by a sensitivity row.

---

## A10 — NVM digital readout costs 2x an SRAM bit

**Statement.** `NVM_READ_J_PER_BIT = 2.0 × DEFAULT_TECH.e_sram_bit` (≈ 0.31 pJ/bit).

**Why needed.** It prices the "attention stays digital but weights are still resident
in NVM" branch. This is the branch that *beats* the hybrid at batch ≥8 for small
models, so the constant decides the headline verdict.

**Derivation.** A ReRAM array read through a sense amplifier carries the array's wire
capacitance and the sense-amp offset calibration, so it should cost more than a
6T SRAM read but far less than an off-chip DRAM read. 2x is a judgement call with no
published basis that I could verify. **This is the weakest assumption in the study.**

**Sensitivity, from `roofline.json` `sensitivity.rows` (7B, batch 1):**

| NVM read | Norn J/token | NVM-digital J/token | crossbar gain |
|---|---|---|---|
| 0.25x SRAM | 2.375e-04 | 6.034e-04 | 2.54x |
| 0.5x SRAM | 2.504e-04 | 8.166e-04 | 3.26x |
| 1.0x SRAM | 2.761e-04 | 1.243e-03 | 4.50x |
| 2.0x SRAM (baseline) | 3.275e-04 | 2.096e-03 | 6.40x |
| 4.0x SRAM | 4.304e-04 | 3.801e-03 | 8.83x |

The crossbar gain is monotone in this constant and never falls below 2.5x, so H1's
batch-1 verdict is *robust* to it. The batch-8+ losses for 125M are likewise robust —
the constant would have to drop 4x below SRAM for the verdict to flip.

**How it could be wrong.** By an order of magnitude in either direction. A
crosspoint array with a shared sense amp and no per-column calibration could approach
SRAM; a naive design with per-column analog buffering could be 10x worse.

**Falsifying experiment.** `experiments/a3/` read-path energy from the device model,
or a published array measurement.

**Status.** ASSUMPTION, weakest link, swept.

---

## A11 — Analog MATVEC cost is DAC + ADC + V²ΣG·t + TIA, with ideal conduction

**Statement.** `TileGeometry.energy_per_matvec_j` sums those four terms and nothing
else.

**Why needed.** It is the entire analog energy model.

**Derivation.** Shown inline in the class docstring. The conduction term is an
**ideal lower bound**: it assumes every device sits at the full read voltage. A real
crossbar has IR drop, so the actual dissipation comes from the nodal solve and will
differ — typically *less* total current but with hot spots, so the sign of the error
is not obvious.

**How it could be wrong.** Missing terms: row-driver switching, clock tree,
reference generation, leakage (charged nowhere in A1), and the write/programming
energy of the array. Leakage at `0.05 W/mm²` over 3373 mm² would be 169 W, which
would dwarf everything in this study. **That omission is material and is why
`docs/limitations.md` L1 exists.**

**Falsifying experiment.** `experiments/a3/` nodal solve gives the simulated
conduction term; leakage needs a real PDK.

**Status.** ASSUMPTION, with a known and quantified omission (leakage).

---

## A12 — Batch-B decode requires B sequential passes over each tile

**Statement.** `analog_matvecs ∝ batch`, not constant in batch.

**Why needed.** It is what makes the crossbar lose at large batch. If it were wrong,
H1 would hold at every batch.

**Derivation.** A crossbar tile holds one input vector in its row DACs at a time; the
column ADCs digitise one output vector. Serving B tokens means B DAC/ADC cycles unless
the tile is replicated B times or the converters are time-interleaved. The model
charges B passes and assumes *no* replication, which is the cheapest-tile arrangement.

**How it could be wrong.** Real designs batch at the ADC by time-interleaving several
column samples, which amortises the converter's static power but not its conversion
energy. The model already charges conversion energy per sample, so interleaving would
not change the verdict — but a design with B replicated arrays would shift the
tradeoff toward area, not energy.

**Falsifying experiment.** `simulator/hybrid/scheduler.py` in A4, once a real
tile-sharing policy exists.

**Status.** ASSUMPTION, and directly responsible for the batch-scaling result.

---

## A13 — Latency is a roofline lower bound, never an attainable number

**Statement.** Every `latency_s_per_token` in `roofline.json` carries
`latency_is_lower_bound: true`.

**Why needed.** To stop anyone quoting 69,431 tokens/s for the 7B model. That number
is `1 / (analog settling + digital roofline)` with no queueing, no kernel launch, no
memory conflict, no stalls, and perfect overlap.

**Derivation.** Per-layer serialisation is modelled (`layers × passes × t_read`), but
within a layer all arithmetic is assumed perfectly parallel and the digital and analog
units perfectly overlapped.

**How it could be wrong.** It is wrong in one direction only: real latency is larger.
A controller model in `norn/controller/` will replace it.

**Falsifying experiment.** `experiments/a4/` controller sweep; simulation on this host
measures *simulation* time, which is not hardware latency and must never be substituted.

**Status.** ASSUMPTION, conservative in the safe direction.

---

## A14 — Non-linear fp32 op counts are engineering estimates

**Statement.** `fp32_op_count` charges 16d for LayerNorm, 4·h·seq for softmax, 9·d_ff
for SiLU, 12·h·head_dim for RoPE, per layer.

**Why needed.** These are the ops analog CIM cannot do, so they bound the hybrid's
floor. They are 6.4% of the 7B hybrid energy, so an error here moves the total by a
few percent only.

**Derivation.** Counted from the arithmetic of each operation, not measured. `exp` is
charged as one multiply, which understates it.

**How it could be wrong.** A real kernel spends more on data movement around softmax
than on the arithmetic; that traffic is charged separately (KV read in SRAM) but the
softmax's own SRAM round-trips are not.

**Falsifying experiment.** Profile `norn/runtime/transformer.py` against a
cycle-accurate digital model in A2.

**Status.** ASSUMPTION, small in magnitude.

---

## A15 — SRAM-resident digital is feasible only up to 200 MB

**Statement.** `sram_budget_bytes = 200 MB`; models above that are marked
`feasible: false` with an explicit reason string, and report no energy.

**Why needed.** To avoid the dishonest move of comparing Norn against an impossible
machine.

**Derivation.** ~200 MB is the ceiling of on-chip SRAM on a leading-edge package
(MI300: 256 MB across 8 stacks, but that is not one die). It is deliberately generous.

**How it could be wrong.** It is generous, so the SRAM comparison is *stronger* than
reality — again, unfavourable to Norn.

**Falsifying experiment.** Not needed; the budget only ever makes the competitor
stronger.

**Status.** ASSUMPTION, conservative in the safe direction.

---

## Cross-reference

| assumption | where it lives | in the sensitivity sweep? |
|---|---|---|
| A1, A2 (wire R, C) | `TileGeometry.r_wire_col_ohm`, `c_device_f` | no — see `docs/roadmap.md` phase 2 |
| A3, A4 (G range, V_read) | `TileGeometry.g_min_s`, `g_max_s`, `v_read_v` | no |
| A5, A6 (area) | `TileGeometry.feature_size_m`, `adc_area_um2` | no |
| A7 (ADC rate) | `TileGeometry.adc_power_w` | partly, via the ADC-bits sweep |
| A8 (reference machine) | `REFERENCE_ACCELERATOR` | no |
| A9 (DRAM bit energy) | `DRAM_J_PER_BIT_*` | yes — two rows |
| A10 (NVM read) | `NVM_READ_J_PER_BIT` | yes — five-point sweep |
| A11 (analog cost terms) | `TileGeometry.energy_breakdown_j` | partly, via the ADC-bits sweep |
| A12 (batch passes) | `norn_hybrid` | no — but all four batch sizes are reported |
| A13 (latency bound) | `_row` | flagged, not swept |
| A14 (fp32 ops) | `fp32_op_count` | no |
| A15 (SRAM budget) | `REFERENCE_ACCELERATOR` | no |
