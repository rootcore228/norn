# A2 → next person: digital CIM handoff

## What is done and trustworthy

The digital path is a **hardware model**, not a matmul wrapper. A call to
`DigitalBackend.linear` does exactly these modelled operations:

1. one rounding at activation quantisation (RNE + saturate);
2. tiled int8×int8 (or int4×int4) accumulation into a modelled `acc_bits`
   accumulator with an explicit per-lane overflow mask;
3. one int32 multiply + rounding right shift at requantisation;
4. one float dequantisation and a float bias add.

Every assertion about exactness is `assert_array_equal` against the oracle's
independent integer path, not a tolerance. Every latency is `cycles / clock_hz`
with the clock stated. Every energy figure comes from `EnergyLedger`. There is no
`result = W @ x` anywhere in `norn/digital/` or `simulator/digital/`.

**Do not "optimise" the tiling or MAC code into a dense matmul.** The whole value
of this subsystem is that the integer arithmetic goes through the same
orientation, padding and accumulator-width path a chip would. If you shortcut it,
the accuracy numbers stop meaning anything.

## How to use it

```python
from norn.core.contracts import LayerShape, MatVecRequest
from simulator.digital.backend import DigitalBackend
from simulator.digital.pipeline import DigitalConfig

be = DigitalBackend(DigitalConfig(
    weight_bits=8, act_bits=8, output_bits=8,
    tile_rows=128, tile_cols=128, clock_hz=1e9, n_pes=4,
))
be.prepare(LayerShape("q_proj", 768, 768), W)      # W is (N, K)
y  = be.linear(MatVecRequest("q_proj", x=x, bias=b))
st = be.stats()          # digital_macs, modelled_latency_s, modelled_energy_j, extra
```

`DigitalBackend(..., weight_traffic="dram")` gives the weight-streaming baseline
Norn exists to beat. `weight_traffic="none"` is an ablation; **never** quote it as
a headline.

For a whole-model latency estimate without running any arithmetic, use
`Scheduler(cfg, PeConfig(...)).plan([LayerJob(...), ...])` — that is the same
cycle model the live path uses (`test_charge_matvec_matches_plan_for_one_layer`
enforces it).

## What does not work, in priority order

### 1. Grouped (block-wise) INT4 scales are not on the backend path

`norn.digital.quant.quantize_per_group` works and is measured (see
`docs/digital_cim.md` §2.1: +3.3 to +10.1 dB weight SQNR at INT4, +8.9 dB
end-to-end on outlier-heavy weights — the single biggest accuracy lever at 4
bits). But `DigitalBackend` runs per-channel because `norn.core.contracts.QuantTensor`
carries exactly one scale per axis, and that file is the coordinator's.

**To fix:** propose to the coordinator that `QuantTensor` gains an optional
`group_size` (or that `norn/digital` exposes a `GroupedQuantTensor` alongside it),
then teach `simulator.digital.pipeline.run_layer` to (a) accumulate per group,
(b) apply one integer multiplier per (group, output column) instead of one per
column, and (c) charge the extra `K/group_size - 1` requant multiplies and the
`N * K/group_size` scale-register SRAM. The requantiser already supports a
full elementwise `ratio` array (`requantize` with a full-shape ratio), so the
arithmetic half is done — it is the plumbing that is missing.

Until then, **any INT4 accuracy claim from this backend is a per-channel claim.**
Do not quote the grouped numbers as if they were the default.

### 2. The activation quantiser is the INT4 bottleneck

Measured INT4 layer SQNR is 11.2–12.1 dB, well below the ~20 dB weight-only
figure, because a max-abs INT4 activation scale over Gaussian activations is a
step of ~0.86σ. Grouped weights cannot fix this. Options if someone wants better
INT4: per-token + per-group activations, or an activation-aware output-scale
search. Neither is implemented.

### 3. SRAM read dominates at batch 1, and the scheduler under-charges it

90.4 % of a batch-1 weight-stationary layer's energy is the SRAM weight read
(`docs/digital_cim.md` §6.2). The *cycle* model does not charge bank conflicts:
`SramBank.words_for` counts word crossings and `AddressGenerator` models an
interleaved layout, but the scheduler's `cycles_load` is bandwidth-only. Real
contention would raise load cycles. If you extend the scheduler, that is the first
thing to fix, and the ratio to watch is whether load cycles overtake compute
cycles at batch 1 (they nearly do at 128² tiles).

### 4. Cycle model is a model

`rows + cols - 1` systolic fill, `pipeline_depth` for the requant stage, wave
barriers at job boundaries. These are documented design choices, not extracted
timings. Use the latency numbers for *relative* comparison across configurations,
never as an absolute prediction for a specific silicon implementation.

### 5. One audit test in A5's suite is failing for a reason outside this subsystem

`tests/integration/test_audit_digital.py::test_digital_contract_conformance`
fails on `['bias_detail', '_informational']`. Both are *informational* entries that
`tests/regression/differential.py::check_backend_contract` puts into its result
dict (a detail string and a list of non-boolean keys), which the caller at
`test_audit_digital.py:115` then compares against `True`. Every actual boolean
check passes — including `bias_applied` at 1.2e-17 error. It is a bug in the
audit's own helper, not in `DigitalBackend`, and it is A5's file to fix. Do not
"fix" it by making `DigitalBackend` report fewer checks.

### 6. Smaller gaps

- No sparsity / zero-skip. `QuantTensor.zero_point_energy` exists and nothing
  consumes it.
- DRAM is a single stream: bandwidth + 64 B burst + latency. No refresh, no
  banks/channels.
- Single clock domain, no DVFS, no NoC.
- The analytic output-scale policy assumes independent unit-variance activations;
  with ≥128 calibration samples the `calibrated` policy is better (39.8 vs 37.2 dB).

## Invariants the next person must not break

These all have tests. If you change the code and they fail, the change is wrong,
not the test.

1. **Orientation.** `WeightTile.g_codes[r, c] == W_codes[n0+c, k0+r]`. The transpose
   happens in `prepare_tiles` and nowhere else. Tiled == untiled, bit-exactly, on
   non-square shapes (`test_tiled_matvec_equals_untiled_matvec_non_square`).
2. **Row-tiles accumulate, column-tiles are disjoint.** `TileMap.run` uses `+=` on
   `n0:c1`. Overwriting there returns only the last K-block and still looks
   plausible.
3. **Two rounding points per layer, no more.** Activation quantisation and
   requantisation. The accumulator is exact.
4. **Saturation, never wraparound**, everywhere: `saturate_int`, the requant clamp,
   the accumulator clamp, and the int64 product-headroom check.
5. **`adc_conversions == dac_conversions == 0`** for this backend. A nonzero value
   corrupts every analog-vs-digital comparison.
6. **`modelled_latency_s` comes from cycles and a clock.** Never from
   `time.perf_counter`. `simulation_seconds` is host time and is labelled as such.
7. **`bits_needed` is a sufficient bound, `exact_bits_needed` is the minimum.**
   `TileConfig.validate` enforces the former. Do not relax it to make a design fit.
8. **Bit-serial must stay bit-identical to parallel.** The sign is applied per
   weight cell, not to the summed partial products.
9. **Every `ledger.add` note must be machine-checkable** (finding P-002):
   `<formula>(<operand>=<value>, ...)` with at least one numeric operand, built
   through `norn/digital/energy_note.py` — never an f-string written by hand. If
   you add a new energy event, add a helper and a rule to
   `tests/unit/test_digital_energy_note.py`, or A5's `audit_ledger` will classify
   it `UNREPRODUCIBLE` and the number stops being defensible.

## Files

| Path | Contents |
|---|---|
| `norn/digital/quant.py` | quantise, calibrate (max-abs, MSE search), group, per-token activations, metrics |
| `norn/digital/mac.py` | integer MAC, overflow/saturation, `bits_needed`, bit-serial |
| `norn/digital/tiling.py` | `TileConfig`, `prepare_tiles` (the transpose), `TileMap`, `MapReport`, `map_shape` |
| `norn/digital/requant.py` | Jacob integer multiplier, `round_shift` (scalar + per-lane), float baseline, comparison |
| `norn/digital/memory.py` | SRAM banks, DRAM, address generator, `MemoryTrace`, bank striping |
| `norn/digital/energy_note.py` | the `<formula>(<operand>=<value>)` note convention that makes every ledger event auditable |
| `norn/digital/scheduler.py` | `LayerJob`, `PeConfig`, `Scheduler.plan`, `Scheduler.charge_matvec`, `ExecutionPlan` |
| `simulator/digital/pipeline.py` | `DigitalConfig`, `prepare_layer`, `run_layer`, `output_scale_analytic` |
| `simulator/digital/backend.py` | `DigitalBackend` (ComputeBackend) |
| `docs/digital_cim.md` | full architecture + equations + measured results |
| `experiments/a2/run_*.py` | the three experiments |

Run the tests: `cd /home/meth/norn && ./py -m pytest tests/unit tests/numerical -q -k digital`
(299 pass). Everything under `experiments/a2/raw_data/` regenerates in under 60 s.
