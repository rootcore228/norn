# Gate 2 — ADC Scheduling, Chip Geometry and Throughput

**Provenance:** SIMULATED (analytic area and latency model). No chip, no RTL, no
place-and-route. Nothing here is a measurement.

**Scripts**
- `scripts/phase5/coordinator_gate2_geometry.py` — resolves the contradiction Agent C flagged
- `scripts/phase5/coordinator_gate2_frontier.py` — the frontier across sharing ratio
- `tests/phase5/test_gate2_frontier.py` — 18 tests

**Raw data**
- `raw_data/phase5/coord_gate2_geometry.json`
- `raw_data/phase5/coord_gate2_frontier.json`

---

## 1. The contradiction that was never resolved

`phase4/raw_data/a3_scheduling.json` carries a field written by its own author:

```json
"known_contradiction": "08_ENERGY_AUDIT §5 states 7B INT4 needs 16 dies at
 204,800 converters each = 3.28M converters and 164 W. The stated chip geometry
 (400 tiles x 512x512 = 1.049e8 cells/die) gives 16 dies = 1.68e9 cells = 6.7 Gbit,
 but 7B INT4 = 28 Gbit. This model uses the tile grid, so 7B FFN -> 42 dies.
 CONTRADICTION flagged, not resolved."
```

Phase 5 has no owner for Gate 2, so the coordinator resolved it. The resolution is
not "one of the two numbers is wrong" — it is that **neither is a property of the
architecture.** Both are consequences of two unstated choices.

### 1.1 The Phase-4 die was 99.94% empty

`400 tiles x 512 x 512 = 1.049e8 cells`. At 6F²/28 nm each cell is 0.004704 µm², so
those cells occupy

```
1.049e8 x 0.004704 µm² = 4.93e5 µm² = 0.49 mm²
```

of an **800 mm²** die — **0.06% cell utilisation.** The die was not sized by memory.
It was sized by a tile-count choice, and the "42 dies" figure is simply
`4.33e9 FFN weights / 1.049e8 cells per die`.

The area-limited capacity of an 858 mm² reticle is **9.6e10 cells** — 915× more than
the Phase-4 model assumed. So the model was not conservative about silicon; it was
describing a die that would never be built.

### 1.2 Why you cannot simply fill the die with cells

Because a crossbar needs a converter per column, and the area ratio is brutal:

| element | area | 
|---|---:|
| one 6F² cell | 0.0047 µm² |
| one 8-bit SAR ADC | ~1,500 µm² |
| **ratio** | **≈ 320,000 : 1** |

A column of 512 cells occupies `512 x 0.0047 = 2.41 µm²`. One converter for that
column occupies 1,500 µm² — **623× the cell area of the column it reads.** So at
R = 1 (one converter per column) the die is 98% ADC and 2% memory. That is the real
constraint, and it is why Phase 4's "99% area is converters" observation was correct
even though its absolute areas were not.

## 2. The actual coupling: sharing ratio R

Sizing law for a die of area A with `rows` per column and R-way sharing:

```
C x (cell + periphery) + (C / rows / R) x adc  <=  A
```

Resulting frontier for **7B INT4**:

| R | dies | static ADC bias | tile time | ms/token | ADC area / silicon |
|---:|---:|---:|---:|---:|---:|
| 1 | 24 | 670.8 W | 0.20 µs | 0.007 | 0.98 |
| 4 | 6 | 167.7 W | 0.30 µs | 0.010 | 0.98 |
| 16 | 2 | 41.9 W | 0.60 µs | 0.019 | 0.73 |
| **64** | **1** | **10.5 W** | **1.80 µs** | **0.058** | **0.37** |
| 256 | 1 | 2.6 W | 6.60 µs | 0.211 | 0.09 |
| 1024 | 1 | 0.7 W | 25.8 µs | 0.826 | 0.02 |

**R = 64 is the knee.** Below it you pay dies and static bias for nothing; above it
you pay latency for static bias you no longer need. At R = 64 a single 858 mm² die
holds the entire 7B model at INT4 with 37% of its area in converters.

This is the answer to the contradiction: **there is no single chip count.** 16, 24
and 42 are all points on the same frontier at different unstated R.

## 3. Latency model — and two errors made writing it

A MATVEC drives all rows simultaneously. That is the entire point of a crossbar.
Therefore one 512×512 tile costs

```
t_tile = t_settle + R x (t_conv + t_mux)
```

and a batch-1 token costs `layers x t_tile`, because with the weights resident every
tile of the executing layer runs in parallel.

Two versions of this script were wrong before this one, in opposite directions, both
recorded here because each silently flips the verdict:

1. **Divided by layers-per-die** (`layers/dies`), treating the dies as pipeline stages.
   That is a pipelining illusion: at batch 1 there is no second token to overlap.
   It made more dies look faster.
2. **Charged `rows x R x (t_conv + t_mux)`** — one settle per row and R conversions
   per row. A crossbar does not scan rows for a MATVEC; it drives them together.
   This overstated tile time by a factor of `rows` = 512 and made a passing design
   look failing.

The correct form satisfies both facts: layers are sequential, rows are parallel.

## 4. Gate 2 result

Gate 2 is **≥ 10 tok/s at 7B, batch 1** (frozen in `phase4/CONTRACT.md`).

At batch 1 the budget is `100 ms / 32 layers = 3,125 µs` per tile. The worst
configuration in the frontier (R = 1024) takes 25.8 µs — **121× inside budget.**

| model | precision | Gate 2 |
|---|---|---|
| Qwen2.5-0.5B | INT4 / INT8 | PASS at every R |
| Llama-2-7B | INT4 / INT8 | PASS at every R |
| Llama-2-13B | INT4 / INT8 | PASS at every R |
| 100B-class | INT4 / INT8 | PASS at every R |

**Gate 2 is not a binding constraint.** It never was. It passes at every sharing
ratio, at every model size, with two orders of magnitude of margin on the worst
configuration. Phase 4 reported "PASS conditional, 813 tok/s" and treated the
conditionality as the interesting part; the interesting part is that the gate was
never close to failing.

### 4.1 Why my number exceeds Phase 4's

This model gives ~17,000 tok/s for 7B at R = 64; Phase 4 gave 813 tok/s. The
difference is entirely the **tiles-in-flight cap**: Phase 4 swept `N_TILES` up to
1024 and charged the token as `tiles_total / N_TILES` waves, while this model lets
all 819 tiles of a layer run at once. Both are legitimate models of different
controller designs; neither is a measurement.

**Report Phase 4's 813 tok/s, not this model's 17,000.** The conservative figure is
the defensible one, and the conclusion is identical either way: Gate 2 passes.

## 5. What this changes

1. **Gate 2 should be retired as a decision gate.** It has no discriminating power:
   it separates no two architectures. Keeping it in the pass/fail table implies the
   schedule is a risk when it is not.
2. **Sharing ratio R is a first-class design parameter** that Phase 4 never named.
   It sets dies (24 → 1), static bias (671 W → 0.7 W) and tile latency (0.2 µs →
   25.8 µs) simultaneously. Any energy comparison that fixes R implicitly fixes all
   three, which is how the Gate-3 "bit-serial advantage" artefact arose.
3. **The Phase-4 "42 dies" and "16 dies" figures should not be quoted.** They describe
   a die that is 99.94% empty. The defensible statement is: *"one 858 mm² die holds 7B
   at INT4 with 64-way converter sharing, costing 10.5 W of converter bias."*

## 6. What this does NOT establish

1. **The 0.058 ms/token figure is an upper bound on speed, not a forecast.** It
   charges analog readout only. It omits digital accumulation, requantisation,
   KV-cache traffic, the controller, activation memory reads, and DAC settling.
   Real latency will be higher — how much higher is not modelled here.
2. **Converter area of 1,500 µm² is an assumption**, not a cited design. A published
   8-bit SAR at 28 nm ranges roughly 500–3,000 µm² depending on speed and FoM.
   Halving it halves the converter area term and moves the R = 64 knee toward R = 32.
3. **`t_settle = 200 ns` for a 512-row array is assumed** and is the single largest
   latency term at low R. It depends on wire RC, which depends on the metal stack,
   which is not specified.
4. **No place-and-route.** Cell density is arithmetic. Routing a 512-wide array with
   a column mux does not lay out for free, and the 1.9× periphery multiple is a proxy.
5. **Yield is not modelled.** A 858 mm² die at 28 nm has low but nonzero defect cost.
6. **Analog accuracy is not considered here at all.** A design that passes Gate 2 by
   widening the array may fail Gate 1 by increasing K per column (Phase 2 measured
   38.6 dB at K = 256 versus 40.9 dB at K = 64). The gates are not independent, and
   this report only addresses the timing one.
