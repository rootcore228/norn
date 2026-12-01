# Norn Roadmap

Phases with explicit exit criteria. A phase is not done until its exit criterion is
**demonstrated by a runnable script writing a result file**, per contract §7
(`COMPLETE = implementation + unit tests + at least one integration run`).

Statuses use exactly the contract's vocabulary: `COMPLETE`, `PARTIAL`, `EXPERIMENTAL`,
`NOT IMPLEMENTED`, `BLOCKED`.

---

## Phase 0 — Contract and cost model

**Goal.** A frozen inter-agent contract and a machine-readable architecture
configuration that every subsystem imports instead of re-deriving.

**Deliverables.**
- `docs/COMPONENT_CONTRACT.md` + `norn/core/contracts.py` (FROZEN)
- `norn/core/energy.py` — single energy table, ledger with provenance enforcement
- `norn/core/architecture.py` — `TileGeometry`, `ChipConfig`, `SystemConfig`,
  `MODEL_PRESETS`, `SMALL_SYSTEM`, `DEFAULT_SYSTEM`
- `tests/unit/test_architecture.py` — 28 tests

**Exit criteria.** ✅ All met.
1. `./py -m pytest tests/unit/test_architecture.py -q` → 28 passed.
2. Every `MODEL_PRESETS` entry's derived parameter count is within 15% of its stated
   scale (asserted; full results below).
3. `SMALL_SYSTEM` and `DEFAULT_SYSTEM` both `validate()`.
4. The tile-size tradeoff is quantified with a computed crossing point, not a
   hardcoded tile size.

| preset | derived params | target | error |
|---|---|---|---|
| tiny-20m | 20,185,088 | 20.0M | +0.9% |
| gpt2-125m | 123,532,032 | 125.0M | −1.2% |
| llama-1.3b | 1,364,197,376 | 1.3B | +4.9% |
| llama-7b | 7,241,465,856 | 7.0B | +3.4% |

**Status: COMPLETE.**

---

## Phase 1 — System-level roofline study

**Goal.** Answer H1-H4 with a cost model *before* building anything, so the expensive
work is aimed at the right question.

**Deliverables.**
- `experiments/a1/run_roofline.py` → `raw_data/roofline.json` (96 rows, 6 architectures
  × 4 presets × 4 batch sizes) + `roofline.csv` + 2 PNG figures
- `research/hypotheses.md`, `research/assumptions.md`, `research/literature_review.md`
- `docs/design_decisions.md`, `docs/system_architecture.md`, `docs/dataflow.md`,
  `docs/limitations.md`

**Exit criteria.**
1. ✅ Every row carries `provenance: "estimated"` and a note that no silicon exists.
2. ✅ All three required architectures present plus three controls
   (`nvm-resident-digital`, `dram-fed-digital-hbm3`, `norn-hybrid-full-analog`).
3. ✅ Two sensitivity sweeps (NVM read cost, ADC bits) showing how close the verdict
   is to flipping.
4. ✅ Arithmetic intensity computed and classified against a stated knee.
5. ✅ At least one result that contradicts the project's premise, reported prominently
   (H2 falsified on energy; H3 fails for 125M; L3 ADC bank at 1.02 kW/chip).

**Status: COMPLETE** (as a cost model; it is `PARTIAL` with respect to H1-H6, only two
of which the model can speak to).

**What it decided for later phases.** The ADC bank, not the crossbar, is the binding
constraint (L3). That reprioritises phase 4 ahead of phase 3.

---

## Phase 2 — Tile and device sensitivity

**Goal.** Replace the three weakest assumptions (wire R, junction C, conductance range)
with sweeps, since the tile choice depends on them and the tile choice is ADR-007.

**Deliverables.**
- `experiments/a1/` extension or `experiments/a3/`: sweep `r_wire_col_ohm` over
  1-50 Ω, `c_device_f` over 0.5-20 fF, `g_max` over 1-100 µS
- A tile-size map showing the energy-optimal rows as a function of (R, C), with the
  526.3-row baseline marked

**Exit criteria.**
1. The energy-optimal tile height is reported for at least 5 (R, C) combinations.
2. The result states whether 512 rows survives at the physically plausible
   `c_device_f = 14 fF` (A2's MIM calculation), which is the most likely single way
   ADR-007 is wrong.
3. `tests/unit/test_architecture.py` updated if any default constant changes.

**Status: NOT IMPLEMENTED** (but the `seq_len` axis that phase 2 would have covered is
now swept — see `roofline.json` → `seq_sweep` and limitation L6).

**Why it is second.** It is cheap (pure arithmetic over the existing model) and it
either confirms or overturns the tile decision before A3 commits effort to a 512-row
solver.

---

## Phase 3 — Electrical solve

**Goal.** Replace the ideal-conduction lower bound (L5) with a real nodal solve.

**Owner.** A3, `simulator/analog/solver.py`.

**Deliverables.**
- Sparse nodal assembly, `spsolve` below threshold, Jacobi-preconditioned CG above
- Residual check `‖Av−b‖∞/‖b‖∞ < 1e-10`, raising on failure
- IR-drop and variation sweeps producing SQNR against the float64 oracle

**Exit criteria.**
1. Residual criterion met on every solved geometry.
2. SQNR reported for 6-bit and 8-bit ADC at the target tile size, against the 50 dB
   (≈8-bit equivalent) threshold from `docs/project_vision.md` Q1.
3. The measured conduction energy compared against the analytic
   `V²·ΣG·t` bound, with the discrepancy explained (it should be *lower* in total
   current because of sag, but with hot spots).
4. A test that disables dense matmul and shows the analog path still works — this is
   the anti-cheat test in contract §1.1.

**Status: NOT IMPLEMENTED (A3's scope).**

---

## Phase 4 — Converter architecture — **the critical path**

**Goal.** Make the ADC bank feasible. Until this is done, every absolute number in the
project is invalid (L3: 204,800 converters/chip, 1.02 kW/chip, 97.1% of die area).

**Deliverables.**
- A converter-sharing study: one ADC time-multiplexed over S columns, sweeping S from
  1 to 64, reporting the (area, power, conversion-time) tradeoff
- A time-interleaving study, since conversion energy per sample does not change but
  static power amortises
- An honest floor: what is the best possible ADC area/power per column at 6 bits?
- A revised `TileGeometry` if sharing changes the `adc_samples_per_matvec` count

**Exit criteria.**
1. A configuration with **< 50 W per chip** of ADC power and **< 50% of die area** in
   converters, with the resulting latency penalty stated.
2. If no such configuration exists within the modelled design space, the project
   reports **NO-GO for the analog-CIM architecture** on area/power grounds and pivots
   to the digital-ROM-CIM study. **A clean NO-GO is a successful outcome** per
   `docs/project_vision.md` §6.
3. The tile-size optimum is recomputed with sharing included, since sharing changes it
   (taller tiles buy less when converters are already shared).

**Status: NOT IMPLEMENTED — and it is the highest-priority gap in the project.**

**Why it outranks phase 3.** A more accurate IR-drop model cannot rescue a 1 kW chip.
The converter count is an architectural constraint, not a modelling uncertainty.

---

## Phase 5 — Digital backend and the control experiment

**Goal.** Build the `nvm-resident-digital` control properly, because it is the
comparison that decides H1 and it is currently only arithmetic.

**Owner.** A2.

**Deliverables.**
- `norn/digital/quant.py`, `mac.py`, `tiling.py` per contract §8
- `simulator/digital/backend.py` implementing `ComputeBackend`
- A run of the 20M preset through the digital backend with the ledger populated from
  real op counts rather than the closed-form estimate

**Exit criteria.**
1. `tests/numerical/` differential tests against `simulator/mathematical` pass.
2. int32 accumulation proven exact (overflow analysis asserted for K up to 14336).
3. The digital backend's ledger reproduces `roofline.json`'s `nvm-resident-digital`
   energy within 20% — if it does not, the closed-form model is wrong and every ratio
   in the study moves.
4. **`tests/unit/test_architecture.py` still passes**, since the backend imports
   `TileGeometry`.

**Status: NOT IMPLEMENTED (A2's scope).**

---

## Phase 6 — Accuracy: does 6-bit analog hold the model together?

**Goal.** Answer Q3. Currently completely unmeasured (L4).

**Deliverables.**
- `norn/runtime/transformer.py` running the 20M preset in float64
- The same model with FFN layers through the analog backend at 4/6/8-bit weights
- Perplexity on a held-out set, plus a generation-quality check

**Exit criteria.**
1. Perplexity degradation **< 5%** at the system energy optimum, not merely at a
   precision where the energy advantage has evaporated (this distinction is the whole
   point — `docs/project_vision.md` Q3).
2. Since the ADC-bits sweep says 8 bits costs only 6.6% more, report the accuracy
   curve at 6 and 8 bits so the operating point can be chosen on evidence.
3. **Test the H2 claim properly**: run the `norn-hybrid-full-analog` partition through
   the accuracy harness. If analog attention holds accuracy, ADR-006 should flip,
   because the energy model says full-analog is 0.42-0.71x cheaper.

**Status: NOT IMPLEMENTED.**

---

## Phase 7 — NAUU and multi-chip

**Goal.** Close H5 and H6, both of which currently have no model at all (L9, and H6's
SerDes term exceeds its own threshold).

**Deliverables.**
- `norn/adaptive_update/nauu.py` with atomic swap and rollback
- Write-energy and endurance model in `simulator/device_models/`
- `norn/interconnect/noc.py` with a real topology and traffic pattern (not the
  per-layer broadcast assumed now)

**Exit criteria.**
1. H5: adapter bytes < 1% of base weights **and** adapter write+apply energy < 1% of
   full reprogramming, including endurance cost.
2. H6: inter-chip overhead < 5% of per-token energy at 16 chips. The current model
   reports **9.6%** for 1.3B/batch-1 and **14.1%** for 7B/batch-1, so this fails today
   and a real traffic pattern must show why it would not.
3. A scheduler that pins each layer's KV cache to the chip holding that layer, since
   the 100.7 MB cache at seq 2048 does not fit one chip's 32 MB SRAM.

**Status: NOT IMPLEMENTED.**

---

## Phase 8 — Verification and report

**Owner.** A5.

**Deliverables.**
- `tests/stress/`, `tests/regression/`, `benchmarks/*/run_*.py` with environment
  fingerprints
- `reports/verification_report.md` with severity-classified findings
- Final GO / CONDITIONAL GO / NO-GO recommendation for FPGA, naming exactly which
  questions an FPGA could settle and which still require silicon

**Exit criteria.**
1. Every number in `reports/` traces to a JSON from a runnable script.
2. A reproduction run (`--reproduce`) diffs clean against saved results.
3. The recommendation names the blocking unknowns explicitly — as of phase 1 those are
   the ADC bank (L3) and the accuracy question (L4).

**Status: NOT IMPLEMENTED.**

---

## Dependency graph

```mermaid
graph LR
    P0[Phase 0<br/>contract + cost model<br/>COMPLETE] --> P1[Phase 1<br/>roofline<br/>COMPLETE]
    P1 --> P2[Phase 2<br/>tile sensitivity<br/>NOT IMPL]
    P1 --> P4[Phase 4<br/>ADC architecture<br/>CRITICAL PATH]
    P2 --> P3[Phase 3<br/>electrical solve<br/>NOT IMPL]
    P2 --> P5[Phase 5<br/>digital backend<br/>NOT IMPL]
    P4 --> G{Feasible<br/>converter?}
    G -->|no| NOGO[NO-GO on analog CIM<br/>pivot to digital ROM-CIM]
    G -->|yes| P3
    P3 --> P6[Phase 6<br/>accuracy<br/>NOT IMPL]
    P5 --> P6
    P6 --> P7[Phase 7<br/>NAUU + multi-chip<br/>NOT IMPL]
    P7 --> P8[Phase 8<br/>verification<br/>NOT IMPL]
    NOGO --> P5
```

## The one thing to do next

**Phase 4.** Not phase 2, not phase 3. The roofline study's own numbers say the
converter bank is 97.1% of die area and 1.02 kW per chip; no amount of solver accuracy
or tile tuning changes that. Either a sharing architecture brings it under ~50 W and
~50% area, or Norn is a digital-ROM-CIM project with an analog appendix. Deciding that
is cheap and it is decision-relevant.
