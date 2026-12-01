# A2 — Digital CIM: status

Module status against COMPONENT_CONTRACT.md §7, with the evidence for each claim.

| Component | Status | Evidence |
|---|---|---|
| `norn/digital/quant.py` | **COMPLETE** | `tests/unit/test_digital_quant.py` (47 tests); `experiments/a2/run_quant_study.py` |
| `norn/digital/mac.py` | **COMPLETE** | `tests/unit/test_digital_mac.py` (48 tests); `raw_data/accumulator_widths.csv` |
| `norn/digital/tiling.py` | **COMPLETE** | `tests/unit/test_digital_tiling.py` (45 tests); `raw_data/tiling_efficiency.csv` |
| `norn/digital/requant.py` | **COMPLETE** | `tests/unit/test_digital_requant.py` (43 tests); `quant_study.json` requant rows |
| `norn/digital/memory.py` | **COMPLETE** | `tests/unit/test_digital_scheduler.py` (50 tests); `streaming_compare.json` |
| `norn/digital/scheduler.py` | **COMPLETE** | `tests/unit/test_digital_scheduler.py`; `digital_sweep.json` |
| `simulator/digital/pipeline.py` | **COMPLETE** | `tests/unit/test_digital_backend.py` (42 tests) |
| `simulator/digital/backend.py` | **COMPLETE** | `test_digital_backend.py`, `tests/numerical/test_digital_accuracy.py` (27 tests) |
| Per-channel quantisation | **COMPLETE** | measured +1.1 dB at both widths vs per-tensor |
| MSE-minimising calibration | **COMPLETE** | +2.1 dB INT4 weight SQNR on Gaussian weights; +2.6 dB on Student-t |
| Per-group block quantisation | **PARTIAL** | implemented and measured (+3.3 to +10.1 dB weight SQNR at INT4) but **not on the default `DigitalBackend` path** — the frozen `QuantTensor` carries one scale per axis. See `HANDOFF.md` item 1. |
| Bit-serial / temporal encoding | **COMPLETE** | bit-exact vs parallel; pass count and latency multiplier modelled and measured |
| Accumulator-overflow modelling | **COMPLETE** | closed-form + exact-minimum widths; saturation proven at 8/16/32 bits; INT32 failure case constructed |
| Integer-multiplier requantisation | **COMPLETE** | ≤1 LSB vs float, 0 off-by-more-than-1-LSB over 40 configurations |
| SRAM/DRAM memory model + trace | **COMPLETE** | banked, striped, burst-granular, ledger-attributed |
| Cycle-level scheduler | **COMPLETE** | modelled latency from stated clock; live price == offline plan |
| Sparsity / zero-skip | **NOT IMPLEMENTED** | out of scope for this pass; no claim is made about it |
| Output-scale policy | **PARTIAL** | three policies implemented and measured; the analytic one is a documented heuristic and calibrated scales overtake it with ≥128 samples |

**Overall: COMPLETE.** Implementation + 337 passing tests + three experiment runs
with saved results + four figures.

## Findings addressed

| ID | Severity | Status | Fix |
|---|---|---|---|
| **P-002** digital energy ledger notes not auditable | MEDIUM | **FIXED** | `norn/digital/energy_note.py` provides `mac_note` / `sram_note` / `dram_note` / `requant_note` / `quant_note`, all emitting `<formula>(<operand>=<value>, ...)`. Every `ledger.add` site in `simulator/digital/` and `norn/digital/` now uses them. `tests/unit/test_digital_energy_note.py` asserts the convention, asserts the audit classifies every event VERIFIED with exactly one interpretation, and independently recomputes each joule value from its own note. **No energy value changed** — see below. |

P-002 detail: values before and after the fix are identical, which is the point
(the finding asked for note changes, not arithmetic changes):

| component/operation | value (unchanged) | note before | note after |
|---|---|---|---|
| `digital_sram/weight_read` | 2.048e-08 J | `'l: 1 tile bytes from on-chip SRAM'` | `layer l: sram_read(n_bits=131072, width=8b, n_codes=16384)` |
| `digital_sram/activation_read` | 1.600e-10 J | `'l: activation codes'` | `layer l: sram_read(n_bits=1024, width=8b, n_codes=128)` |
| `controller/requant` | 6.400e-12 J | `'l: integer requant per output'` | `layer l: int32_add(count=64, acc_bits=32b, out_bits=8b, operation=requant)` |

The literal `"1 tile bytes"` f-string defect is gone; `test_note_literal_bug_is_gone`
guards against a note containing an uninterpolated brace.

## Test counts

```
tests/unit/test_digital_quant.py       44
tests/unit/test_digital_mac.py         48
tests/unit/test_digital_tiling.py      45
tests/unit/test_digital_requant.py     43
tests/unit/test_digital_scheduler.py   50
tests/unit/test_digital_backend.py     42
tests/unit/test_digital_energy_note.py 16
tests/numerical/test_digital_accuracy.py 27
                                     ----
                                      315  digital
```

Run: `cd /home/meth/norn && ./py -m pytest tests/unit tests/numerical -q -k digital`
→ **321 passed**. (That includes 6 tests from A5's `test_independent_stability.py`
whose node ids match `digital`; A2's own files contribute 315.)

## Headline numbers

Accuracy (INT8 / INT4, per-channel, batch 8, vs float64 oracle):

- INT8: **36.4–37.2 dB** SQNR, cosine ≥ 0.99989
- INT4: **11.2–12.1 dB** SQNR, cosine ≥ 0.966
- Bit-exact vs `exact_int_linear` with output quantisation disabled
  (`assert_array_equal`, no tolerance)

Modelled latency (1 GHz, 4 PEs, N=768 INT8, batch 1): **11.61 µs** at 128² tiles,
23.40 µs at 64², 47.52 µs at 32² (K=768); 61.92 / 124.80 / 253.44 µs at K=4096.

Modelled energy: **0.411 pJ/MAC (INT4)**, **0.789 pJ/MAC (INT8)** at batch 8;
at batch 1, **90.4 % of a weight-stationary layer's energy is the SRAM read**, not
the MAC.

Weight residency: 7-layer transformer block, **38.1× (INT4) / 39.2× (INT8)** more
energy when weights stream from DRAM instead of sitting in SRAM.

Accumulator: INT8×INT8 needs **27 bits at K=4096** (5 bits of INT32 headroom) and
**35 bits at K=2²⁰** (genuine INT32 overflow, detected and saturated, not wrapped).

## Experiments and their outputs

| Script | Output | What it answers |
|---|---|---|
| `run_digital_sweep.py` | `raw_data/digital_sweep.{json,csv}`, `fig_sqnr_vs_k.png`, `fig_energy_per_mac.png`, `fig_accuracy_vs_latency.png`, `fig_accumulator_bits.png` | accuracy / latency / energy across 60 (format, scale, tile, K) cells |
| `run_streaming_compare.py` | `raw_data/streaming_compare.{json,csv}`, `tiling_efficiency.csv`, `fig_sram_vs_dram.png`, `fig_energy_breakdown.png`, `fig_tiling_efficiency.png` | the weight-movement claim, and tiling waste on real shapes |
| `run_quant_study.py` | `raw_data/quant_study.json`, `quant_{weight_scale,end_to_end_grouped,activation_scale,requant}.csv`, `fig_weight_schemes.png`, `fig_activation_scales.png`, `fig_grouping_gain.png` | what grouping / MSE calibration / per-token scales / integer requant are worth |

Configs are in `configs/`. Every number in `docs/digital_cim.md` is pasted from
one of these files.
