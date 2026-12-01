# FPGA Readiness — digital tile

**Author:** Agent E (FPGA/RTL architecture), Phase 5
**Provenance:** REPOSITORY-DERIVED. Every claim below is read out of the tree at
`/home/meth/norn` and `/home/meth/norn_chip`, or computed from it by
`scripts/phase5/agent_e_readiness.py`. **Nothing here was synthesised, simulated, placed, routed
or measured.** Verilator, Yosys, Vivado, iverilog and SymbiYosys are all absent from this machine
(`shutil.which` → `False` for each; recorded in `raw_data/phase5/e_readiness.json:environment`).
No RTL was written — this document is a specification, as the brief requires.

**What this document does NOT establish.** It does not establish that a tile can be built, that it
will meet timing, what it will cost, or that the architecture is sound. It establishes what the
software model already pins down, what an RTL engineer would have to invent, which of the model's
choices are *testable* on an FPGA and which are not, and — most importantly — which of the
model's behaviours are **not specified anywhere** and would therefore be silently guessed by
whoever writes the RTL first.

---

## 0. How the evidence was produced

```
/home/meth/norn/py scripts/phase5/agent_e_readiness.py
/home/meth/norn/py -m pytest tests/phase5/test_agent_e_readiness.py -q   # 41 passed
```

The script reads the repository and emits one artifact,
`raw_data/phase5/e_readiness.json`, containing: the 13-block table with verdicts, per-block test
counts and test names, 15 measured absence-facts, protocol-vocabulary counts, the K-8 volume count,
the accumulator-width derivation with its 30-row width table and the brief's named K=512 INT8×INT4
case evaluated under both operand conventions, the cycle model, and the scalar readiness score with
the weights it was computed from. (An earlier draft also emitted
`raw_data/phase5/e_accumulator_widths.json`; that file is **stale and superseded** — the width table
now lives in the single JSON, so there is exactly one number to cite and one file to diff. It is left
in place rather than deleted because it is outside this task's write set; ignore it, and it should be
removed by whoever owns that directory.)

`tests/phase5/test_agent_e_readiness.py` (41 tests) asserts the script's own claims against the
repository: that `bits_needed` is `norn.digital.mac`'s formula and not a restatement of it, that
`TileConfig.accumulator_note()` still renders `"bits_needed = 8 + 8 - 2 + ceil(log2 128) + 1 = 22"`,
that the brief's K=512 INT8×INT4 case is 20 bits for quantised operands and 21 for ADC-fed ones, that
the valid/ready vocabulary really is absent, that no EDA tool is recorded as present, that no INT4
packing model exists anywhere in the tree, that the attention path is float only, and that the K-8
reference RTL is still broken in the four specific ways this document cites.

Test counts below are **module-level `def test_` functions**, counted by AST. They are not
parametrised case counts (which are higher — `tests/unit/test_digital_mac.py` collects 48 cases from
32 functions). The distinction is recorded in the JSON so nobody later compares the two numbers and
concludes something moved.

**What was verified, what was only read, and what is assumed.** Three different levels of confidence
appear in this document, and they are not interchangeable:

- *Verified by execution.* Every number produced by `agent_e_readiness.py`, and every arithmetic claim
  in §2.5 and §2.5.1: the width formula, the tightness of the bound in both directions, the K=512
  INT8×INT4 result under both operand conventions, the saturating behaviour of
  `mac_array_full` at 19/20/21 bits, the requant rails, the `Scheduler` cycle counts (99/132/330/1,122
  and the throughput table in §2.4), the `map_shape` efficiencies, the absence-facts (each one
  re-checked by an independent regex in the test file), the test-function counts, and the K-8 defects
  quoted in §1.2. All of it is reproducible with the two commands above.
- *Read but not executed.* The K-8 RTL's structure and its 19 instantiations, the top-level port list
  borrowed in §2.1, `k8_reset_sync`'s 2-stage pattern, and the K-8 synthesis/STA reports. The RTL was
  read line by line for the defects cited; it was **not** elaborated, because no simulator or
  synthesiser exists on this machine. The synthesis and STA numbers are quoted *as the reports state
  them*, with their own limitations, and are not re-derived.
- *Assumed, and labelled where used.* (a) That 100 MHz is reachable by a 32×32 tile with 1,024
  LUT-based MAC lanes — §2.4's throughput numbers scale linearly with that figure and are wrong if it
  is. (b) That the converter bank can be made stallable, which §2.7 *requires* rather than assumes.
  (c) That an FPGA part with ≥1,024 DSP slices or the LUT budget for them exists at a price the
  project would pay — no part was selected, so "fits one FPGA" in §2.0 is a sizing argument, not a
  fit result. (d) The readiness weights in §6 are a judgement, stated as such.

**Unknown, and marked unknown rather than guessed:** the achieved Fmax of this design on any real
part; the resource cost of a 1,024-lane MAC array in LUTs vs DSPs; the real DRAM latency behind the
weight loader; whether `Scheduler`'s zero bank-conflict assumption costs 1% or 40% in practice; and
the area or timing of anything in an ASIC. None of these is estimated anywhere below.

---

## 1. Readiness table

Verdict definitions (from the script, condensed from `STATUS_DEFINITION` in
`scripts/phase5/agent_e_readiness.py`):

- **READY** — an RTL engineer could start today. Every behaviour needed, including edge cases, is
  pinned by an executable reference *and* a test, and no behaviour is left as a modelling choice.
- **NEEDS-REWRITE** — an executable software model exists and is tested, but at least one required
  behaviour is unmodelled, heuristic, contradicted elsewhere in the repository, or expressed in
  floating point where hardware needs fixed point.
- **SPEC-ONLY** — the block is named in prose or a configuration flag, but nothing executable behaves
  like it.
- **ABSENT** — not modelled, not specified, and not named anywhere the search covers.

The scale judges **whether RTL can be written without asking a question**. It deliberately does not
judge whether RTL exists, because in the main repository none does.

**"Exists as RTL" is *none* for all thirteen blocks.** The main repository contains **zero** Verilog
files (`find /home/meth/norn -name '*.sv' -o -name '*.v'` → empty; recorded as
`e_readiness.json:rtl_inventory.main_repo_verilog_count = 0`). The only RTL anywhere in the project is
the abandoned K-8 tree outside the repo (§1.2), which is not a model of this architecture and does not
compute a matvec. So the "Exists as" column records *software* coverage only.

"Tested" counts **module-level `def test_` functions found by AST**, attributed to the block by the
files the block's behaviour lives in. It is not evidence of RTL testing, because there is no RTL.
Parametrised case counts are higher (`tests/unit/test_digital_mac.py` collects 48 cases from 32
functions) and the JSON records the distinction so nobody later compares the two numbers and concludes
something moved.

| # | Block | Exists as (software / RTL) | Tested | Verdict | Specific gap |
|---|---|---|---|---|---|
| 1 | controller | software only, 3/3 symbols | 24 — `tests/unit/test_controller_interconnect.py` | **NEEDS-REWRITE** | No command protocol and no register map. `norn/controller/controller.py` is a Python object with methods; the tile's byte-level control interface is invented, not specified. |
| 2 | scheduler | software only, 5/5 | 50 — `tests/unit/test_digital_scheduler.py` | **NEEDS-REWRITE** | The cycle model is explicitly *not* RTL (`docs/digital_cim.md`: "Cycle model, not RTL") and charges no SRAM bank-conflict penalty, so a real tile will be slower than `cycles_for_pass` predicts by an unquantified amount. |
| 3 | tile interface | software only, 6/6 | 56 — `tests/unit/test_digital_tiling.py` + `tests/numerical/test_digital_accuracy.py` | **NEEDS-REWRITE** | `WeightTile` has no wire protocol: no port list, no beat format, no addressing. `TileConfig` is a frozen dataclass (elaboration-time constants — good), but nothing says how a tile is loaded or drained. |
| 4 | accumulator | software only, 5/5 | 57 — `tests/unit/test_digital_mac.py` (32) + `tests/numerical/test_digital_accuracy.py` (25) | **NEEDS-REWRITE** | **The clip policy is inconsistent inside the project.** `mac_array_full` clips to `[-2**(acc_bits-1), 2**(acc_bits-1)-1]`; `fixedpoint.saturate_int` and `RequantMultiplier.apply` clip to `±(2**(bits-1)-1)`. The two differ by exactly one code (−2³¹ vs −2³¹+1 at 32 bits). Only the requant side is pinned by tests. |
| 5 | bit-serial logic | software only, 3/3 | 32 — `tests/unit/test_digital_mac.py` | **NEEDS-REWRITE** | `bit_serial_dot` exists and asserts bit-identity with `mac_array`, but `bit_serial_group` is a field of `TileConfig` and **not** of `DigitalConfig`, so no pipeline can select it. A tile could not be configured into the mode the model supports. |
| 6 | memory interface | software only, 5/5 | 28 — `tests/unit/test_memory_rom_hierarchy.py` | **NEEDS-REWRITE** | `AddressGenerator` models interleaving but nothing charges conflicts; `SramBank` is single-ported and the scheduler does not know it. There is also no ROM interface at all — the target technology is a mask ROM (`reports/phase5/MEMORY_AREA_REPORT.md`), which has no write port, while the model only has SRAM and DRAM. |
| 7 | buffering | named in a flag only, 2/2 symbols | 50 (scheduler's, not the buffer's) | **SPEC-ONLY** | `double_buffered` is a boolean in `PeConfig`; no depth, no fill/drain, no occupancy, no full/empty logic anywhere (`\bfifo\b`, `watermark`, `fill_level`, `buffer_depth` and `\bdepth\b` all occur **zero times** in `norn/digital/`). `Scheduler` takes `max(compute, load)` and therefore assumes the load is *perfectly* hidden — an infinite-prefetch assumption that no finite buffer provides. |
| 8 | valid/ready handshake | **neither** | 0 | **ABSENT** | The tokens `valid_i`, `valid_o`, `ready_i`, `ready_o`, `handshake`, `stall`, `backpressure`, `full_o`, `empty_o` occur **zero times** across `norn/digital/*.py` and `simulator/digital/*.py`. No `AXI`, no `valid/ready` spelling in `docs/`. There is no module `norn.digital.protocol`. |
| 9 | reset | **neither** | 0 | **ABSENT** | No reset model. `\breset\b` occurs zero times in `docs/*.md`; the only code hits are `reset()` on a NoC and a memory hierarchy (clearing a routing table and a cache, not returning a state machine to idle) and `reset_stats()`, which clears *simulation counters* and explicitly leaves weights programmed. No `rst_ni`, no reset domain, no power-on values; `norn.digital.reset` does not exist. |
| 10 | error handling | **neither** | 0 | **ABSENT** | 93 `raise` sites across `norn/digital/` + `simulator/digital/`, all Python exceptions. No `error_code`, no `error_o`, no `status_register`, no sticky flag. An RTL tile cannot raise; nothing says what it does instead. |
| 11 | ADC interface | software only, 4/4 | 21 — `tests/physical/test_adc.py` | **NEEDS-REWRITE** | `ADCConfig`'s code range is `[-2**(b-1), 2**(b-1)-1]` — the negative extreme **is** reachable in the analog model but is never emitted by Norn's symmetric quantiser, so a tile fed by real converters sees a code the golden model never produces. Volts→codes only: no handshake, no back-pressure, no column-done. |
| 12 | quantizer (dequant/pack) | software only, 7/7 | 75 — `tests/unit/test_digital_quant.py` (44) + `test_digital_requant.py` (31) | **NEEDS-REWRITE** | Dequantisation/requantisation are fully specified arithmetically (best-covered block) but **there is no packing model at all** — `pack`, `nibble` and `unpack` occur zero times in `norn/digital/` and `simulator/digital/`, so the INT4 memory format a tile must read is undefined. The *output scale* is also a heuristic (analytic 6σ tail, 37 dB; calibrated 42 dB) computed on the host at prepare time; nothing says where the multiplier comes from at run time or when it may change. |
| 13 | attention datapath | float reference only, 7/7 | 82 — `tests/unit/test_runtime_transformer.py` (43) + `tests/unit/test_runtime_ops.py` (39) | **NEEDS-REWRITE** | Exists only as fp64 numpy: 20 `float64` casts in `norn/runtime/ops.py`, and `int8`, `fixed_point`, `quant` occur **zero times** in `ops.py` or `transformer.py`. No fixed-point attention datapath exists to copy, so an RTL engineer would have to invent the entire softmax/scale/KV-precision story. |

**Counts: 0 READY, 9 NEEDS-REWRITE, 1 SPEC-ONLY, 3 ABSENT.**

Two deliberate consequences of this table are worth stating plainly.

First, **nothing is READY.** The earlier draft of this document marked *tiling* READY and counted it
separately from the tile interface. That was wrong on the brief's definition and wrong on its own
terms: tiling's arithmetic is pinned, but tiling *is* the tile interface, and the tile interface has
no wire protocol, so an RTL author still has to invent the thing that connects it to anything. Folding
tiling into row 3 and applying "would an RTL engineer have to ask a question" gives NEEDS-REWRITE. The
test suite pins this rather than trusting the prose:
`test_nothing_is_ready_and_the_ready_rule_is_still_exercised` asserts the READY set is empty *and*
that the verdict function still returns READY when nothing is missing, so the empty set is a measured
fact and not a rule that has been quietly broken.

Second, **the three ABSENT rows are all in the same category**: they are the behaviours that only
exist when hardware exists. A Python model computes a matrix product and never has to decide what
`ready` means, what a flop does at power-on, or what a tile does when a descriptor is malformed. These
are not research gaps — they are one page of specification each, and §5 orders them first.


### 1.1 Behaviour an FPGA must reproduce bit-exactly, and the function that defines it

This is the list an RTL engineer implements against. Each row is a *definition*, not a description.

| behaviour | defining function | pinning test |
|---|---|---|
| activation quantisation: RNE then symmetric saturate | `norn.digital.quant.quantize` → `norn.core.fixedpoint.saturate_int` | `test_digital_quant.py::test_rounding_is_rne_not_half_away`, `::test_saturate_int_used_by_quant_is_the_shared_kernel` |
| weight transposition W→G and tile layout | `norn.digital.tiling.prepare_tiles` (the single transpose helper, contract §2) | `test_digital_tiling.py::test_orientation_is_wrong_if_not_transposed` |
| padded rows/cols are **zero codes**, and pads scale by 1.0 | `prepare_tiles` | `test_digital_tiling.py::test_padded_rows_and_cols_are_zero_codes` |
| the MAC itself: int8×int8 → exact int, no rounding, no intermediate requant | `norn.digital.mac.mac_array_full` → `norn.core.fixedpoint.accumulate_int` (re-exported by `mac`) | `test_digital_mac.py::test_k_equals_4096_worst_case_int8_fits_int32`; `test_digital_accuracy.py::test_accumulation_order_is_irrelevant_for_integers` |
| accumulation across row-tiles is a **sum into the same lanes**, never an overwrite | `norn.digital.tiling.TileMap.run` (`out[:, t.n0:c1] += res.values[...]`) | `test_digital_tiling.py::test_tiled_matvec_equals_untiled_matvec_non_square` |
| overflow is **per output lane**, and saturates rather than wraps | `mac_array_full` (`overflowed`, `saturated`) | `test_digital_mac.py::test_saturation_never_wraps_sign`, `::test_overflow_mask_is_per_lane` |
| requantisation: 31-bit multiplier, round-half-away-from-zero on magnitude, saturate to ±qmax | `norn.digital.requant.RequantMultiplier.apply` + `round_shift` | `test_digital_requant.py::test_apply_never_emits_int8_min`, `::test_integer_requant_matches_float_within_one_lsb`, `::test_multiplier_renormalises_at_power_of_two_boundary` |
| multiplier derivation from a real ratio | `multiplier_from_scale` (TFLite algorithm) | `test_digital_requant.py::test_multiplier_reproduces_ratio` |
| the ratio itself: `s_y` from the 6σ analytic tail | `simulator.digital.pipeline.output_scale_analytic` | `test_digital_accuracy.py` (whole-layer SQNR) |
| cycle accounting | `norn.digital.scheduler.Scheduler.cycles_for_pass` | `test_digital_scheduler.py::test_latency_is_cycles_over_clock` |

### 1.2 The old K-8 RTL is a reference for structure only

`/home/meth/norn_chip/norn/rtl/asic/` (26 `.sv`, 3,245 lines) **compiles and synthesises and never
computes a real matvec.** Four independent reasons, all verifiable in the tree:

1. `k8_top.sv` instantiates 19 submodules and `K8_CIM_MACRO` is not one of them. The analog macro's
   interface exists as top-level ports (`cim_rom_addr_o`, `cim_dac_code_o`, `cim_adc_valid_i`,
   `cim_adc_data_i`) wired straight through to `k8_tile_controller`, but nothing drives them. The
   datapath is open-circuit at the ADC input.
2. `k8_cim_macro_bb.sv`'s behavioural stand-in uses `get_conductance(row,col) = ((row+col) % 15) + 1`
   — a synthetic pattern, not weights. Even in simulation mode it cannot compute a matvec.
3. `tb/asic/tb_k8_top.cpp` contains **7 `CHECK` invocations, of which 4 cannot fail.** Three are
   literally `CHECK(1, "… accepted (no hang)")` (lines 149, 187, 216) and a fourth, line 238, ends
   `CHECK(v == 0x0u || dut->host_req_ready_o == 0 || 1, …)` — terminated by `|| 1`, so it always
   passes. The three that can fail are lines 111, 112, 117: `host_req_ready_o` high after reset,
   `irq_o` low after reset, and an MMIO scratchpad write/read returning `0xDEADBEEF`. **The
   testbench never checks a computed value.** The ADC test drives
   `dut->cim_adc_data_i = 0xABABABABABABABABULL` — a constant, so even in simulation the datapath
   cannot produce a matvec. (`e_readiness.json:rtl_inventory.k8_reference` records
   `tb_check_calls: 8`, which counts the `#define` line as well; `tb_unconditional_checks: 3` counts
   only the `CHECK(1,` form, so it undercounts the vacuous checks by one. The prose here is the
   careful count.)
4. `k8_accumulator.sv:38` is `accum_q[i] <= accum_q[i] + ...` with no saturation, and `overflow_o` is
   driven to `1'b0` in the *same* `accum_en_i` branch that does the add — so the flag is cleared on
   every accumulate and can never latch, i.e. overflow is undetectable by construction. This is the
   wrapping accumulator that `norn/core/fixedpoint.py:saturate_int`'s docstring exists to warn about:
   *"wrapping is what a buggy accumulator does, and it turns a small rounding error into a
   catastrophic sign flip."*
   Further defects in the same tree: `k8_adc_controller.sv:20` `assign sample_ready_o = enable_i;`
   (ready ignores downstream) and `:41` `parity_error_o <= (...) && 1'b0;` (permanently zero);
   `k8_small_fifo.sv:29` `assign full_o = (count_q == DEPTH[CNT_W-1:0]);` truncates DEPTH to
   `CNT_W` bits; `k8_reset_clock.sv:34` `assign clk_o = clk_i & (enable_i | test_enable_i);` — a
   combinatorial clock AND, a glitch hazard.

Its synthesis evidence is also weaker than it looks. `k8_top_smoke_synth_stat.rpt` reports
**20,849.6 µm²**, but line 18 says `"Area for cell type $_DFF_P_ is unknown!"` and line 21 reports
sequential area `0.000000 (-nan%)` — 4,232 flip-flops are unpriced, so the area is **combinational
only, a lower bound**. `k8_top_smoke_sta.json` reports `fmax_estimate_mhz: 939.2` with
`longest_path_ns: 1.0647`, but every endpoint has `arrival_ns: 0.0953` — zero wire load, no extracted
parasitics, one corner, Nangate45, and a **smoke geometry of 2 tiles × 8×4**, not the production
array. 939 MHz is not a credible Fmax for anything, and the config that produced it is 256× smaller
than the target.

The useful thing to take from K-8 is the *decomposition* (reset/clock, host, scheduler, dispatch,
tile, barrier, memory, energy, debug) and the negative lessons above.

---

## 2. Specification for one minimal digital tile

### 2.0 Geometry, and why this one

The brief asks for the *minimal* tile. Minimal means: small enough to fit one FPGA and to be
verifiable exhaustively, large enough that every port and every behaviour of the production array is
exercised. **32×32 output-stationary, INT8×INT8, 32-bit accumulator, 8-bit output.**

| rows | `bits_needed(rows,8,8)` | weight tile | load cycles @512 b/cyc | compute @B=1 | multipliers per PE |
|---|---|---|---|---|---|
| 16 | 19 | 256 B | 4 | 31 | 256 |
| **32** | **20** | **1,024 B** | **16** | **63** | **1,024** |
| 64 | 21 | 4,096 B | 64 | 127 | 4,096 |
| 128 | 22 | 16,384 B | 256 | 255 | 16,384 |

Note what this table does *not* decide: the register width. It is **32 bits at every geometry**,
because the binding constraint is the full-K reduction, not the tile pass (§2.5). So geometry is
chosen on fit and throughput, not on width. 32×32 × 4 PEs = 4,096 multipliers, which is one
mid-range FPGA; the project's software default of 128×128 × 4 PEs = 65,536 multipliers is larger
than any single FPGA's DSP count. The production array and this tile are the *same RTL* with
different elaboration parameters, because `TileConfig` is a frozen dataclass — every one of its
fields is a compile-time constant.

(For that reason `e_readiness.json` reports the tile-pass width as **22 bits**: the script evaluates
the project's *default* geometry, 128×128, which is what the software actually runs today. The spec
below elaborates the same formula at 32×32 to get 20. Both numbers are the same function at
different `ROWS`; neither is the register width.)

The 20 in that table is a `bits_needed` value, which bounds operands by `2**(b-1)-1` — the range the
quantiser emits. An ADC can reach `-128`, and that costs one bit at the tile pass (§2.5.1). It costs
nothing at the register, which is 32 bits for the reason in §2.5.

Justification against the model: `norn.digital.tiling.TileConfig(rows=32, cols=32, weight_bits=8,
act_bits=8, acc_bits=32)` is a legal configuration (`validate()` accepts it — `required_acc_bits`
is 20 ≤ 32), and the Qwen2.5-0.5B shapes are all multiples of 32 (896/32 = 28, 4864/32 = 152,
151936/32 = 4,748), so at 32×32 the tile map has **zero padding waste** — `map_shape().efficiency`
is exactly 1.0. At 128×128 it is also 1.0 (896 = 7×128, 4864 = 38×128), so nothing is lost by
shrinking except per-tile efficiency of the *fill* (63 cycles of fill for 1,024 MACs is worse than
255 for 16,384).

### 2.1 Ports

Parameters (elaboration time, mirroring the frozen `TileConfig`):
`ROWS=32`, `COLS=32`, `ACT_BITS=8`, `WEIGHT_BITS=8`, `ACC_BITS=32`, `OUT_BITS=8`, `ADC_BITS=8`.
Derived: `A_W = ROWS*ACT_BITS = 256`, `W_W = COLS*WEIGHT_BITS = 256`, `O_W = COLS*OUT_BITS = 256`,
`COL_W = $clog2(COLS) = 5`.

**Clock and reset**

| port | dir | width | meaning |
|---|---|---|---|
| `clk` | in | 1 | single clock domain, rising edge |
| `rst_ni` | in | 1 | asynchronous assert, synchronous deassert (§2.8) |

**Runtime configuration (registers, not parameters)**

| port | dir | width | meaning |
|---|---|---|---|
| `cfg_bitserial_i` | in | 1 | 0 = parallel MAC (`cfg.passes == 1`); 1 = 2-bit serial groups (`passes == 4`), matching `TileConfig.bit_serial_group=2` |
| `rqc_we_i` | in | 1 | write one requant column's coefficients |
| `rqc_col_i` | in | `COL_W` | which output column |
| `rqc_m0_i` | in | 32 | `RequantMultiplier.m0`, must satisfy `0 ≤ m0 < 2**31` (§2.6) |
| `rqc_shift_i` | in | 7 | `RequantMultiplier.shift`, must satisfy `0 ≤ shift ≤ 62` |
| `rqc_ready_o` | out | 1 | all `COLS` columns have been written since reset |

**Command and status**

| port | dir | width | meaning |
|---|---|---|---|
| `start_i` | in | 1 | pulse: begin one tile visit |
| `busy_o` | out | 1 | a visit is in progress |
| `done_o` | out | 1 | one-cycle pulse when the visit's last output beat was accepted |
| `error_o` | out | 1 | sticky: `error_code_o != 0` |
| `error_code_o` | out | 4 | §2.9 |
| `status_ovf_o` | out | `COLS` | per-column sticky saturation mask for the last visit |
| `cycle_count_o` | out | 32 | cycles the last visit actually took — the number to compare against `cycles_for_pass` |

**A-operand stream** (activation codes; one row of `ROWS` codes per beat, broadcast to all `COLS`
columns)

| port | dir | width | meaning |
|---|---|---|---|
| `act_src_i` | in | 1 | 0 = `act_*` stream from SRAM; 1 = array driven by `adc_*` stream |
| `act_valid_i` | in | 1 | a row of `ROWS` activation codes is present |
| `act_ready_o` | out | 1 | the skew buffer can accept a row |
| `act_data_i` | in | `A_W` | `ROWS` codes, code *r* in bits `[r*ACT_BITS +: ACT_BITS]`, two's complement |
| `act_last_i` | in | 1 | this is the final row of the K-block |

**Weight load** (write port into the double-buffered weight store)

| port | dir | width | meaning |
|---|---|---|---|
| `w_valid_i` | in | 1 | |
| `w_ready_o` | out | 1 | |
| `w_data_i` | in | `W_W` | one tile row: `COLS` weight codes G[r][0..COLS-1] |
| `w_row_i` | in | `1+$clog2(ROWS)` | `{buffer_sel, row}`; `ROWS=32` → 6 bits |
| `w_last_i` | in | 1 | final row of this buffer |

**Output stream** (one beat per batch row after requantisation)

| port | dir | width | meaning |
|---|---|---|---|
| `out_valid_o` | out | 1 | |
| `out_ready_i` | in | 1 | |
| `out_data_o` | out | `O_W` | `COLS` output codes, symmetric range `[-127, +127]` |
| `out_ovf_o` | out | `COLS` | per-column accumulator-saturation mask for this beat |
| `out_last_o` | out | 1 | final batch row of the visit |

**ADC interface** (only meaningful when `act_src_i == 1`)

| port | dir | width | meaning |
|---|---|---|---|
| `adc_valid_i` | in | 1 | the converter bank has a settled sample per column |
| `adc_ready_o` | out | 1 | the tile can accept a sample vector |
| `adc_data_i` | in | `COLS*ADC_BITS` (=256) | `COLS` codes, column *c* in bits `[c*ADC_BITS +: ADC_BITS]`, output-stationary order |
| `adc_last_i` | in | 1 | final sample vector of the K-block |
| `adc_overrun_o` | out | 1 | sticky: a sample arrived while the FIFO was full |

**Golden-compare (debug) port** — without this the RTL cannot be checked against
`LayerResult.accumulators`, which is the exact int64 pre-requant value.

| port | dir | width | meaning |
|---|---|---|---|
| `dbg_acc_valid_o` | out | 1 | accumulator column `dbg_acc_col_o` is presented |
| `dbg_acc_ready_i` | in | 1 | |
| `dbg_acc_col_o` | out | `COL_W` | |
| `dbg_acc_data_o` | out | 32 | raw `ACC_BITS` accumulator, **pre-requant, pre-saturation** |
| `dbg_acc_ovf_o` | out | 1 | this column saturated |

The debug port is what makes rung 2 of the verification ladder possible: `mac_array_full` returns
`values` (exact) *and* `saturated`, and a tile that only exposes post-requant output could not
distinguish "the requant is wrong" from "the accumulator was wrong".

### 2.2 Protocol

Every stream is valid/ready, beat-granular, with the standard stability rule:

> **P1.** Once `X_valid` is asserted it remains asserted, and `X_data` remains stable, until the
> rising edge on which `X_valid && X_ready` both hold. A transfer occurs on that edge and only that
> edge.

Requirement that immediately follows — and that the K-8 RTL violates — is:

> **P2.** `X_ready` must be a function of downstream state only. It must never be
> `assign ready = enable`. (`k8_adc_controller.sv:20` does exactly this, so it accepts a sample the
> FIFO cannot store.)

**What happens when ready drops mid-transfer.** There is no "mid-transfer" for a beat: a beat is
atomic at a clock edge. If `out_ready_i` is low on the edge, the beat is not transferred and
`out_valid_o`/`out_data_o` hold their values indefinitely. The tile therefore has an unbounded stall
capability on *output* — which is safe, because it also back-pressures the accumulator, which
back-pressures `act_ready_o`, which back-pressures the activation source. The chain is closed and no
data is dropped. The only stream that cannot stall indefinitely is the ADC (§2.7), and that is why
it has a FIFO and an overrun flag rather than an assumption.

`start_i` while `busy_o` is high is a protocol violation: it is ignored and sets `error_code = 3`.
`w_valid_i` while `busy_o` is high is legal and targets the *other* buffer (`w_row_i[MSB]`), which is
precisely what double buffering means.

### 2.3 Timing — cycles per operation

One "MAC-block" = one tile visit = `ROWS × COLS` output elements over a K-block of `ROWS`.

| operation | cycles | source |
|---|---|---|
| weight load, one tile (1,024 B at 512 b/cycle) | 16 | `Scheduler.cycles_for_pass`: `load = ceil(rows*cols*weight_bits / sram_bits_per_cycle) = ceil(8192/512)` |
| wavefront fill + compute, batch B | `ROWS + COLS + B - 2` = `62 + B` | same function: `compute = passes * (rows + cols + batch - 2)` |
| requantisation, batch B | `B * COLS` = `32B` | same: `requant = batch * cols` |
| pipeline drain | 4 | `PeConfig.pipeline_depth` |
| **total per visit** | `max(compute, load) + requant + 4` = `max(62+B, 16) + 32B + 4` | same: `visit + requant + pipeline_depth` |

At B=1 that is 63 + 32 + 4 = **99 cycles**. The model's own numbers for 32×32:

| batch | compute | load | requant | total | MACs | MACs/cycle | % of peak |
|---|---|---|---|---|---|---|---|
| 1 | 63 | 16 | 32 | **99** | 1,024 | 10.34 | 1.01% |
| 2 | 64 | 16 | 64 | 132 | 2,048 | 15.52 | 1.52% |
| 8 | 70 | 16 | 256 | 330 | 8,192 | 24.82 | 2.42% |
| 32 | 94 | 16 | 1,024 | 1,122 | 32,768 | 29.20 | 2.85% |

Two things this table says that matter:

1. **`load` is fully hidden.** At every batch, `load = 16 < compute`, so `max(compute, load) =
   compute`. This is *only* true because `double_buffered=True`. With one buffer the model charges
   `compute + load` — 79 instead of 63 at B=1, i.e. +16 cycles, +16% latency. So the second weight
   buffer is not an optimisation, it is required to match the model.
2. **Requantisation dominates from B=2 upward**, and the array runs at 1–3% of its peak. The model
   charges a full column serialisation (`B*COLS` cycles) after every visit. This is a property of
   the *model*, and an FPGA would measure it. It is the single largest reason the projected
   throughput is low, and no RTL cleverness fixes a serialisation the reference counts as serial.

### 2.3.1 Buffering — every buffer, its depth, and the arithmetic that sets it

A depth without a derivation is a guess, and a guess that is too small is silent corruption while one
that is too large is silent area. Each of the five buffers below is sized by a number that already
exists in the model.

| buffer | depth | bytes | why this depth |
|---|---|---|---|
| weight store, per buffer | `ROWS × COLS` codes = 1,024 | 1,024 B | one tile is exactly `cfg.rows × cfg.cols` codes. `TileConfig.weight_bytes_per_tile = rows*cols*weight_bits/8` — at 32×32×8 that is 1,024.0 exactly. |
| weight store, number of buffers | **2** | 2,048 B | `PeConfig.double_buffered=True`. Not an optimisation: `cycles_for_pass` charges `max(compute, load)` with two buffers and `compute + load` with one, so a single-buffer tile is +16 cycles per visit (+16% at B=1) and *cannot* match the model's cycle count at any batch. |
| activation skew buffer | `ROWS` beats of `ROWS` codes = 1,024 | 1,024 B | the fill is `ROWS + COLS - 1` cycles, which is exactly what a skew buffer of `ROWS` stages produces: row *r* is delayed by *r* cycles so every cell in the array sees its operand at the same time. Depth `ROWS` is the minimum that realises `compute = rows + cols + batch - 2`; any shallower and the fill would be shorter than the model, any deeper and it would be longer. |
| ADC sample FIFO | 16 vectors (`COLS` codes each) | 512 B | the longest single stall in one visit is `load = 16` cycles at 512 bits/cycle (§2.3). 16 entries is the smallest power of two that covers it; the converter bank is allowed to run ahead by exactly the length of the worst load stall and no further. |
| output register | 1 beat (`COLS` codes) | 32 B | output-stationary: `COLS` accumulators are drained once per batch row, `requant = batch * cols` cycles gives one column per cycle, so a single-beat register plus the requant pipeline is sufficient. Deeper would only add latency to `done_o`. |

Total on-chip storage: 2,048 + 1,024 + 512 + 32 B = **3,616 B ≈ 3.5 KiB ≈ 29 Kb**, i.e. **two**
18 Kb block RAMs on a mid-range FPGA. That is the whole memory footprint of a tile — the model's
weights live in ROM beside the array, not inside it (`reports/phase5/MEMORY_AREA_REPORT.md`).

The one place the model is optimistic and this spec must not be: `Scheduler` takes `max(compute,
load)` and thereby assumes the load is *perfectly* hidden, which is only true given the double buffer
*and* the assumption that a tile load can always complete within `compute` cycles. Here `load = 16`
against `compute ≥ 63`, so there is a 47-cycle margin and the assumption is safe. At 128×128 the
margin is `256` vs `255` — **one cycle** — so at the production geometry a single bank conflict in a
weight load breaks the model immediately. `docs/digital_cim.md` §11 admits the model charges no
conflict penalty; at 128×128 that omission is worth more than the entire margin.

### 2.4 Throughput

Stated clock: **100 MHz** (deliberately conservative — the K-8 smoke STA's 939 MHz is meaningless
for the reasons in §1.2, and an FPGA with LUT-based 32-bit multiply-accumulate over 1,024 lanes
will not reach 200 MHz without a pipelined array).

- sustained, B=1: **10.34 MACs/cycle = 1.03 GMAC/s per PE**
- during the compute phase only: 1,024/63 = **16.25 MACs/cycle**
- peak (if the array were never idle): 1,024 MACs/cycle = 102.4 GMAC/s — **never achieved** by the
  cycle model, and the table above is the honest number.
- one Qwen2.5-0.5B token = 494.0 M MACs. With `charge_matvec`, 32×32, `n_pes=4`:
  11,939,004 cycles → 119.4 ms at 100 MHz → **8.4 tok/s**; `n_pes=1`: 2.09 tok/s.

For scale: Gate 2 asks for ≥10 tok/s **at 7B**. At 0.5B, 8.4 tok/s with four PEs is the number this
geometry supports, and it is short of the Gate-2 rate on a model 14× smaller — which is the
quantitative reason the 32×32 tile is a *verification* vehicle, not a performance vehicle. The
128×128 geometry reaches 33.9 tok/s at the same clock and PE count; the 64×64 reaches 17.0.

### 2.5 Accumulator width — derived, not guessed

The project's formula is `norn/digital/mac.py:bits_needed`:

```
    |x*w| <= qa*qw < 2**(a-1) * 2**(w-1) = 2**(a+w-2)
    |acc| <= K * 2**(a+w-2) = 2**(a + w - 2 + ceil(log2 K))
    B >= a + w - 2 + ceil(log2 K) + 1          (signed headroom bit)
```

> **Where the formula actually lives.** `docs/COMPONENT_CONTRACT.md` §3 does not derive it: it states
> "Accumulation is int32 and **exact**" — the answer without the arithmetic. The derivation's authority
> is `norn/digital/mac.py`, in the module docstring and in `bits_needed`; its restatement in code is
> `TileConfig.accumulator_note()`. `norn/core/fixedpoint.py` is the source of truth for *behaviour* —
> `accumulate_int` defines what the sum is (exact, int64, no intermediate rounding) and `saturate_int`
> defines what happens at the rail — but it is **not** the source of truth for the *width*: it carries
> a **looser** statement at `norn/core/fixedpoint.py:99-101`, "sum of K products of int8 x int8 needs
> `2*7 + ceil(log2 K)` bits. For K = 4096 that is 26 bits", against `bits_needed`'s 27. The two
> differ by the explicit signed headroom bit. This spec derives the width from `bits_needed` — the
> stricter one — and takes the arithmetic from `accumulate_int`, and the two cannot silently swap
> places without a test failing: `test_mac_formula_is_stricter_than_the_fixedpoint_docstring`.

> **A third statement, and it is wrong in the other direction.** `docs/design_decisions.md:100-123`
> (ADR-004, FROZEN) says "A 4-bit × 4-bit product needs 8 bits; summing K = 14336 of them needs
> `8 + log2(14336) ≈ 22` bits" and concludes "int32 has 10 bits of headroom". The method omits the
> sign bit, which is exactly the omission that `norn/core/fixedpoint.py`'s docstring makes; for 4-bit
> operands it happens to land on the safe answer (`bits_needed(14336,4,4) = 21`), but the *method*
> would understate an 8-bit case by one bit. ADR-004's conclusion (int32, exact, requantise once) is
> right; its arithmetic is not, and this document uses `bits_needed`, not the ADR prose. Anyone
> quoting "10 bits of headroom" should quote the formula instead.

Here `a = act_bits`, `w = weight_bits`, and `K` is the number of terms actually summed. Three
evaluations, at the project's own design point (INT8×INT8):

| K | `bits_needed(K,8,8)` | meaning |
|---|---|---|
| 32 | **20** | one 32-row tile pass |
| 4,864 | **28** | the full reduction of the widest layer in the target model (`down_proj`, shape (896, 4864), so K = 4864) |
| 131,072 | 32 | the largest K that still fits 32 bits |

**The register is 32 bits, and the derivation is the second row, not the first.** A tile pass needs
only 20 bits, but `TileMap.run` accumulates across row-tiles into the same output lanes:

```python
out[:, t.n0:c1] += res.values[..., ]      # norn/digital/tiling.py:459
```

so the hardware register holds the *full-K partial sum* — for K=4864, **28 bits** — and 32 gives
4 bits of headroom. Deriving 20 bits and building a 20-bit register would produce a tile that fits one
pass (the worst case, `32 × 127 × 127 = 516,128`, is just inside the 20-bit signed maximum of
524,287) and overflows on the **second** row-tile of every K=4864 layer, of which there are 152. That
failure has an existing name in this repo:
`tests/unit/test_digital_tiling.py::test_tile_accumulator_width_uses_tile_rows_not_layer_k` asserts
`bits_needed(32,8,8) == 20` **and** `bits_needed(4096,8,8) == 27` in the same test, precisely so
that nobody mistakes the tile-pass bound for the register width.

Verification of the bound: `e_readiness.json:accumulator` re-derives the closed form, compares it to a
brute-force worst case (`±K·127·127`) for every K in the table, and reports `bits_needed` is never
*below* the exact requirement and is at most one bit above it (equality at every power of two; one
spare bit at K=129, where `ceil(log2 129)` jumps to 8 but only 129 terms are actually summed).

**The one case where `bits_needed` is not sufficient** is the ADC path, and §2.5.1 works it out in
full: `bits_needed` assumes operands are bounded by `2**(b-1)-1`, and a real converter can emit
`-2**(b-1)`. At K=512 INT8×INT4 that is the difference between 20 bits (quantiser operands) and 21
(ADC operands). Since the register is 32 bits and sized by the full-K reduction this never bites at
the design point, but anything that quotes a *tile-pass* width for the analog path must add the bit.

Consequence for the datapath: at INT8, a 32-bit accumulator saturates only at K ≈ 133,120
(`((2**31)-1)//(127*127) = 133,144`, so 4,160 tile passes = K 133,120). No layer in the target model
comes near it. Saturation is therefore **unreachable in the documented design point but must still
be implemented and flagged**, because a future model with a larger K, or an INT4 weight with an
INT8 activation (K ceiling 2,097,152), reaches it — and because `mac_array_full`'s whole purpose is
to report it rather than hide it (`test_digital_backend.py::test_overflow_is_reported_not_hidden`).

#### 2.5.1 The brief's arithmetic, spelled out: K = 512, INT8 × INT4

This is the case the brief asks for by name, so here it is term by term rather than by formula.

**Step 1 — the largest single product.** An 8-bit activation code is two's complement, so its
magnitude is at most `2**(8-1) = 128` in the negative direction (`-128`) and `2**(8-1) - 1 = 127` in
the positive. A 4-bit weight code likewise reaches `-8` and `+7`. The largest magnitude product is
therefore `128 × 8 = 1024`, or `127 × 7 = 889` if both operands are at their positive maximum. Doing
it as a power of two: `|x·w| ≤ 2**(8-1) · 2**(4-1) = 2**11 = 2048` is the safe over-estimate, and the
exact worst case is `1024` — 11 bits of magnitude in the first case, 10 in the second.

**Step 2 — the largest sum of K = 512 of them.** `512 × 1024 = 524,288 = 2**19`. With the symmetric
convention (`127` and `7`, which is what the quantiser actually emits — it never emits `-128`, see
`test_digital_quant.py::test_negative_full_scale_code_is_never_emitted`) it is
`512 × 127 × 7 = 455,168`, which is not a round number and therefore the one that must be checked
rather than reasoned about by exponent.

**Step 3 — signed headroom.** A signed accumulator holding both signs needs one bit more than the
magnitude needs, otherwise the positive range is a factor of two smaller than the negative range.
`524,288` has bit length 20, so a value of magnitude `2**19` needs **20 bits** to be represented as a
signed number: the range of a 20-bit signed integer is `[-524,288, +524,287]`.

**Step 4 — the answer.**

```
B = act_bits + weight_bits - 2 + ceil(log2 K) + 1
  = 8 + 4 - 2 + 9 + 1
  = 20 bits
```

`ceil(log2 512) = 9` exactly (512 is a power of two, so there is no rounding slack). The result is
**20 bits**, and it is *tight*, not merely sufficient: a 19-bit signed accumulator holds at most
`2**18 - 1 = 262,143`, and `455,168 > 262,143`, so 19 bits overflows on the very first vector of the
worst case. Both directions were executed against the reference implementation, not derived on paper:

```
bits_needed(512, 8, 4)            -> 20
max_abs_accumulator(512, 8, 4)    -> 455168        (symmetric, qa=127, qw=7)
mac_array_full([[127]*512], [[7]*512],    acc_bits=19) -> any_overflow=True,  saturated=262143
mac_array_full([[127]*512], [[7]*512],    acc_bits=20) -> any_overflow=False, value=455168
mac_array_full([[-128]*512], [[7]*512],   acc_bits=20) -> any_overflow=False, value=-458752
mac_array_full([[-128]*512], [[-8]*512],  acc_bits=20) -> any_overflow=True,  saturated=524287
mac_array_full([[-128]*512], [[-8]*512],  acc_bits=21) -> any_overflow=False, value=524288
```

That last pair is the one to read carefully, because it is the difference between the model's own two
conventions and it is where an implementer can be quietly wrong. If both operands are allowed their
reachable negative extreme (`-128` activation from a real ADC, `-8` weight), the true sum is
`+524,288`, which is *exactly* `2**19` — and `2**19` is **not representable** in 20 bits signed
(`[-2**19, 2**19 - 1]`). So under the full-two's-complement reading, **20 bits is insufficient by one
code and 21 bits are needed**; under the symmetric reading that `norn/digital/mac.py:bits_needed` and
`max_abs_accumulator` assume (operands bounded by `2**(b-1)-1`), 20 is exact. `bits_needed` is
therefore correct for the *quantiser's* output range and one bit short for the *ADC's* range. The
consequence is spelled out in §2.7 and is the reason the ADC path needs its own vectors in rung 1:
**an INT4-weight tile fed by real converters must carry 21 bits at K=512, not 20.**

For the spec's actual register this changes nothing, because the register is 32 bits and sized by the
full-K reduction (§2.5), not by one tile pass. It changes what the *tile-pass* claim means, and that
claim is what §2.0's geometry table quotes — so the table's 20 is a `bits_needed` value, not a
guarantee against an ADC-sourced `-128`.

**Step 5 — the full-K version of the same case.** Nothing sums only 512 terms: `TileMap.run`
accumulates across row-tiles into the same lanes, so K is the layer's input width. At the target
model's widest layer (K = 4,864, INT8 × INT4):

```
B = 8 + 4 - 2 + ceil(log2 4864) + 1 = 8 + 4 - 2 + 13 + 1 = 24 bits
```

and at the largest K in the study (14,336): `8 + 4 - 2 + 14 + 1 = 25 bits`. All of them fit the 32-bit
register with ≥7 bits to spare, which is why §2.5's conclusion is that the accumulator is not the
binding constraint. The 20-bit number is the *tile pass*; the 32-bit number is the *register*; the two
differ by the row-tile count, and confusing them produces a design that overflows on the second tile
of every layer (§2.5).

### 2.6 Requantisation datapath

Pinned by `RequantMultiplier.apply`. RTL must reproduce:

- product: `ACC_BITS × 31` → 63 bits (one DSP slice). Measured across 40,000 random ratios,
  `multiplier_from_scale` yields `m0 ∈ [2**30, 2**31)` and `shift ∈ [1, 54]`, **never negative**.
- rounding: add `1 << (shift-1)`, then arithmetic right shift. Round-half-away-from-zero on the
  *magnitude*, which is what `round_shift` does (`mag = |a|; (mag + (1<<(n-1))) >> n; sign back`).
  A plain `>>` biases toward −∞ and the bias accumulates over 100+ layers — the module docstring
  says so explicitly.
- saturation: clip to `[-127, +127]`, **not** `[-128, +127]`. Pinned by
  `test_digital_requant.py::test_apply_never_emits_int8_min`.
- the pre-multiply saturation branches (`big`, `too_big` in `apply`) are **defensive and
  unreachable** at this design point: since `m0 < 2**31`, `2**62 // m0 ≥ 2**31`, so no int32
  accumulator times `m0` can exceed 2⁶². Measured minimum of that quotient across 40,000 ratios:
  2,147,486,265. The RTL should still implement them (they cost one comparator) but must not rely on
  them for correctness.

### 2.7 ADC interface

**How a converted value is presented.** The converter bank presents all `COLS` codes for one
accumulator column in parallel on `adc_data_i`, accompanied by `adc_valid_i`. The tile accepts the
vector when `adc_ready_o` is high; both then deassert for one edge. Codes are two's complement
`ADC_BITS` wide, column *c* in bits `[c*ADC_BITS +: ADC_BITS]`.

**Why parallel-per-column and not per-row.** In the analog path the crossbar produces one
*accumulator* per column, not one product per row — the whole point of the crossbar is that the
summation happens in the wire. So the digital side of the hybrid datapath receives the *finished*
partial sum for column *c* and must add it to that column's register, not run a MAC. This is exactly
what `simulator/hybrid/backend.py` does (`n_adc = batch * out_features` — one conversion per output
element) and what `simulator/digital/backend.py` explicitly refuses to do (`adc_conversions += 0`,
with the comment "No analog domain: an ADC/DAC conversion here would be a modelling error").

**Back-pressure.** The ADC is the only source that cannot be stalled arbitrarily, so:

- depth-16 sample FIFO (`16 × 256 b = 512 B`). Derivation: the requant stage accepts one column per
  cycle over `COLS` cycles, and the longest single stall in `cycles_for_pass` at this geometry is
  `load = 16` cycles. 16 entries is the smallest power of two that covers the worst stall.
- `adc_ready_o` deasserts when the FIFO has fewer than 2 free slots, leaving one slot for a sample
  already in flight.
- the converter bank **must be stallable**: it holds its in-flight conversion until `adc_ready_o`
  rises. A free-running converter that cannot stall is not acceptable, because the only alternative
  is silent sample loss, which is silent arithmetic corruption — the exact failure class
  `test_saturation_never_wraps_sign` exists to prevent.
- if a sample nonetheless arrives with the FIFO full, `adc_overrun_o` latches and `error_code = 2`.
  The tile does not silently drop it; it stops and says so.

**What "column done" looks like.** There are two distinct completions, and conflating them is the
easy mistake:

1. *A column's conversion is done* — `adc_valid_i` with the column's code in its field. One beat
   carries all `COLS` codes because the converter bank converts in parallel per column; there is no
   per-column handshake. This is not an event the tile acts on individually.
2. *A column's whole K-block is done* — `adc_last_i` on the final sample vector. That is what closes
   the accumulation window and lets the requant stage drain. `adc_last_i` is the analog
   counterpart of `act_last_i`: both mean "the K-block is complete", and a tile that accepts
   `adc_last_i` without having accumulated the same number of vectors as `act_last_i` would have
   would silently requantise a partial sum. That is `error_code = 5` (`ROW_COUNT`), which is why
   the counter is shared between the two sources rather than kept per source.

There is deliberately no "column done" output pin back to the converter bank. The converter has
nothing to do with the result — it converted a voltage, the tile owns the sum. A per-column done
signal would only exist if the converters were free-running and needed pacing, and §2.7's FIFO
already paces them.

**Width consequence, and it is the reason this section exists.** `-128` is a legal int8 and the MAC
handles it, but `-128 × -8 × 512 = 2**19` is exactly one code outside a 20-bit signed
accumulator (§2.5.1). On the ADC path the tile-pass bound is therefore 21 bits at K=512 INT8×INT4,
not 20. The 32-bit register absorbs this without change; the *claim* about the pass does not. Do not
let a later reader quote the 20-bit tile-pass figure for an analog-fed tile.

**One real mismatch the RTL must handle.** `simulator/analog/adc.py` `ADCConfig` has
`code_min = -(1 << (bits-1)) = -128` and `code_max = +127`, and `sample()` clips to
`[code_min, code_max]` — so `-128` **is** producible by a real converter at the negative rail. Norn's
quantiser never emits it (`test_digital_quant.py::test_negative_full_scale_code_is_never_emitted`).
A tile fed by real ADCs will therefore see a code the golden model never produces. The spec must
state a policy: **the tile passes it through unchanged** (it is a legal int8 and the MAC handles it
correctly), and the golden model used for comparison is extended to emit `-128` in the ADC-path
vectors only. Do not "fix" it by clamping to −127 in hardware — that would silently disagree with
the analog reference in the one configuration the FPGA exists to test.

### 2.8 Reset

**Asynchronous assert, synchronous deassert**, 2-stage (`k8_reset_clock.sv`'s `k8_reset_sync
#(STAGES=2)` is the correct pattern in an otherwise broken tree, and should be reused).

Cleared: every FSM state, `busy_o`, `done_o`, `error_o`/`error_code_o`, `status_ovf_o`,
`cycle_count_o`, `adc_overrun_o`, the FIFO pointers and count, the accumulator bank, the output
register, `rqc_ready_o`, and `cfg_bitserial_i`'s effect (re-sampled).

**Deliberately not cleared, and this is a don't-care with a reason:** the weight store. Weights are
the *state* of a weight-stationary array, and `DigitalBackend.reset_stats()` sets the precedent
explicitly — it zeroes counters and the ledger and notes "Weights stay programmed." On a mask-ROM
target there is no write port to clear them with. The host must load weights before the first
`start_i`; `rqc_ready_o == 0` prevents a visit from starting with no coefficients. There is no
"weights loaded" flag, because a mask ROM cannot be empty — on the FPGA prototype the host asserts
one after loading, and that is prototype scaffolding, not part of the tile.

Do not use `k8_reset_clock.sv`'s clock gate: `assign clk_o = clk_i & (enable_i | test_enable_i);`
is a combinatorial clock AND and will glitch. Use a proper ICG cell or no gating at all.

### 2.9 Error handling

An RTL tile cannot `raise`. The software model raises 93 times across `norn/digital/` and
`simulator/digital/`; every one of those is a *host* error (bad configuration, wrong shape) that in
hardware must become a sticky code, because the alternative is a tile that quietly computes
garbage.

| code | name | set when |
|---|---|---|
| 0 | `NONE` | — |
| 1 | `NO_COEFFS` | `start_i` while `rqc_ready_o == 0` |
| 2 | `ADC_OVERRUN` | sample presented with the FIFO full |
| 3 | `START_WHILE_BUSY` | `start_i` while `busy_o` |
| 4 | `BAD_COEFF` | `rqc_we_i` with `m0 ≥ 2**31` or `shift > 62` (both outside `RequantMultiplier`'s modelled range) |
| 5 | `ROW_COUNT` | `act_last_i` before `ROWS` rows, or `ROWS` rows without `act_last_i` |
| 6 | `BITSERIAL_CONFLICT` | `cfg_bitserial_i` asserted with `WEIGHT_BITS` not divisible by 2 |

Codes are **sticky until reset** and the first code wins (a later, lesser error must not overwrite the
cause). `error_o` is a level, not a pulse, so a host that polls cannot miss it.

**Accumulator saturation is not an error.** It is reported per column on `out_ovf_o` and must not
set `error_code`. The precedent is exact: `test_digital_backend.py::test_overflow_is_reported_not_hidden`
treats overflow as a *reported datum*, and `LayerResult.overflow_lanes` / `overflow_fraction` exist to
be recorded, not to abort the layer.

**The clip-policy decision, stated.** `mac_array_full` saturates to `[-2**31, 2**31-1]` (asymmetric,
the full two's-complement range); `fixedpoint.saturate_int` and the requantiser saturate to
`±(2**31-1)`. The spec chooses the **asymmetric** range for the accumulator register, because that is
what `mac_array_full` returns and therefore what the golden model compares against — and because the
divergence is **unobservable at the tile output**: at 32 bits, both `-2**31` and `-2**31+1` requantise
to `-127` (verified directly). So the choice is free, and taking the golden model's convention means
the debug port matches `AccumulatorResult.values` exactly. It is recorded as a known
inconsistency in `e_readiness.json:accumulator.clip_policy` rather than silently normalised, because
if a future policy ever exposes the difference, this is where it will be found.

---

## 3. Verification ladder

Six rungs, in dependency order: each one is worthless if the one below it is unproven, because a
bug at rung *n* shows up at rung *n+1* as an unattributable mismatch. **Rungs 2–6 have not been
executed.** `shutil.which` returns `False` for `verilator`, `yosys`, `vivado`, `iverilog` and `sby`
(recorded in `e_readiness.json:environment.eda_tools`); Verible was not probed and is assumed absent
because the others are. So nothing below is a result — each rung is a plan with an artifact, an exit
criterion, what it would *prove*, and what it would still *not* establish even if it passed.

### Rung 1 — Python golden model
*Tool:* `/home/meth/norn/py` plus `norn.digital.*` and `simulator.digital.pipeline` as they stand.
No EDA tool required.
*Artifact:* `raw_data/phase5/e_golden_vectors.npz` — per vector: inputs (`x_codes`, `w_codes` or `W`
floats, `TileConfig`, requant `m0`/`shift`) and outputs (`accumulators` int64, `output_codes`,
`saturated` mask, `overflowed` mask), plus a SHA-256 of the file and the seed that regenerates it.
*Reference functions:* `norn.digital.tiling.prepare_tiles`, `tile_matvec_full`, `TileMap.run`,
`norn.digital.requant.RequantMultiplier.apply`, `simulator.digital.pipeline.run_layer`.
*Vectors:* exhaustive small corpus (`ROWS=COLS=2`, every combination of codes in
`{-128, -127, -1, 0, 1, 127}`), boundary corpus (all `qmax`, alternating signs, `-128` on the ADC
path only), requant corpus (ratios spanning `[2**-30, 2**30]`, `shift` at 0/1/62), and 1,000 random
`(k, act_bits, weight_bits, batch)` cases.
*Exit criterion:* every vector regenerates byte-identically from the committed seed; the corpus
contains at least one vector that **overflows** the accumulator and one that reaches both requant
rails, so a passing run cannot be a run of easy cases; and the three width claims in §2.5 are
asserted by the vector set itself (`bits_needed(32,8,8)=20`, `bits_needed(4864,8,8)=28`,
`bits_needed(2**17,8,8)=32`).
*Proves:* the arithmetic the RTL will be compared against is **self-consistent and reproducible**, and
that the model's own edge cases are exercised before any RTL exists.
*Cannot prove:* that the model is *right*. It is one implementation checking itself. It says nothing
about hardware, and a fixed-point datapath can be exactly consistent with a model that is exactly
wrong — this is why rung 1 must be re-derived by hand for a small case (a 2×2 tile with all-`qmax`
inputs, done above in §2.5) rather than trusted because it is green.

### Rung 2 — RTL unit simulation of the MAC
*Tool:* Verilator (open source, absent here) or Vivado Simulator, driving a `.sv` MAC unit alone.
*Artifact:* `tb/unit/tb_mac.sv` + `raw_data/phase5/e_mac_unit.json`.
*Unit under test:* one column's MAC — `ACT_BITS × WEIGHT_BITS` multiplier, `ACC_BITS` saturating
adder, overflow flag, and the two's-complement saturation logic — **not** the tile.
*Stimulus:* *exhaustive* where possible. At 8×8 that is 65,536 operand pairs × 256 accumulator
pre-loads; at 4×4 it is 256 × 256. Drive every operand pair against three accumulator seeds
(`0`, `+max`, `-max`) and check the sum and the saturation flag against `norn.digital.mac.int8_dot` /
`int4_dot` directly, not against rung 1's file.
*Exit criterion:* 100% of the exhaustive operand space matches, including the four
sign/saturation corners (`+max·+max`, `-max·-max`, `-max·+max`, `+max·-max`) at both accumulator
rails. **A single mismatch is a stop-the-line failure** — there is no "within tolerance" at this
rung, and a MAC that is wrong on one corner invalidates every result above it.
*Proves:* the multiplier and saturating adder are bit-exact against the reference *for the unit that
does the arithmetic*, and that no synthesis-relevant width bug exists in the leaf cell.
*Cannot prove:* anything about the array. It does not touch the skew buffer, the accumulation across
tiles, the requant, or the handshake — an exhaustive MAC test passes on a tile that never loads a
weight.

### Rung 3 — Tile-level co-simulation against the Python golden model
*Tool:* Verilator, with the C++ wrapper `tb/tile/tb_norn_tile.cpp`.
*Artifact:* the wrapper plus a pass/fail log committed beside `e_readiness.json`, and
`raw_data/phase5/e_tile_cosim.json` (seed, vector count, mismatch count, cycle counts).
*Method:* replay `e_golden_vectors.npz` through the §2.1 port list, honouring P1/P2. Randomly
deassert `out_ready_i`, `act_valid_i` and `w_valid_i` from a seeded RNG to exercise back-pressure, so
that a tile which only works when nothing stalls cannot pass. On `done_o`, compare `out_data_o`,
`out_ovf_o` and **every `dbg_acc_data_o`** against the golden arrays — the debug port is what
separates "accumulator wrong" from "requant wrong", and without it a mismatch is unattributable.
*Exit criterion:* **0 mismatches** on every vector including overflow and rail vectors; and the
measured `cycle_count_o` equals `cycles_for_pass` for each `(rows, cols, batch)` in §2.3 — 99, 132,
330, 1,122 for B = 1, 2, 8, 32. A cycle-count mismatch is a failure even when the data matches,
because the cycle model is what Gate 2's throughput claim rests on.
*Proves:* the datapath computes the same integers as the model, end to end, under adversarial stall
patterns, and that the model's cycle count is the RTL's cycle count.
*Cannot prove:* that the RTL is *deadlock-free*. A co-simulation that always drives valid data and
eventually raises ready can pass while a reachable state deadlocks — that requires rung 5. Nor does it
prove the scheduler that will feed this tile; rung 3 tests one tile fed by a testbench.

### Rung 4 — Control and scheduler co-simulation
*Tool:* Verilator, cosimulating the tile with the scheduler/controller FSM and a behavioural DRAM
model; plus the Python `Scheduler` as the reference.
*Artifact:* `tb/sched/tb_norn_sched.cpp` + `raw_data/phase5/e_sched_cosim.json`.
*Method:* drive a full layer — not a single tile visit — through `LayerJob` → `ExecutionPlan` → the
RTL scheduler, with the weight loader competing for the same SRAM port as the compute. Compare
per-pass `cycles_compute`, `cycles_load`, `cycles_requant` and `cycles` against
`Scheduler.cycles_for_pass`, and compare the fused layer output against
`simulator.digital.pipeline.run_layer`. Include the two cases the model cannot represent: a
**deliberate bank conflict** (two PEs addressing the same bank in one cycle) and a **load that
exceeds `compute`** (force a narrow `sram_bits_per_cycle`), to measure how far measured time departs
from modelled time. Those two are the `no_bank_conflict_penalty` gap from §1 made executable.
*Exit criterion:* every pass matches on `cycles_compute` and `cycles_requant` exactly; `cycles_load`
matches when there is no conflict; a conflicted run reports a measured slowdown ratio and **the ratio
is recorded, not asserted away**; layer output still bit-exact under conflict (a bank conflict must
cost time, never correctness); and `start` while `busy` produces `error_code = 3` rather than a
second concurrent visit.
*Proves:* the control path sequences the datapath the way the plan says, `max(compute, load)` is
either true or measurably false by how much, and the error contract in §2.9 is reachable.
*Cannot prove:* that the *model* is the right schedule. It can confirm the RTL implements
`cycles_for_pass`; it cannot tell you whether `cycles_for_pass` is a good schedule, and it cannot
price real DRAM — the memory model is behavioural, so DRAM timing here is whatever the model says.

### Rung 5 — Formal assertions on the accumulator and the handshake
*Tool:* SymbiYosys (`sby`, `mode prove`) or JasperGold; absent here.
*Artifact:* `tb/formal/norn_tile.sby` + a proof log with the depth bound stated per property.
*Properties:*
- **F1** no `out_valid_o` without a preceding `start_i` and `busy_o`.
- **F2** `out_valid_o` and `out_data_o` never change while `out_valid_o && !out_ready_i` — the P1
  stability rule. This is the property that would have caught `k8_adc_controller.sv:20`'s
  `assign sample_ready_o = enable_i;`, which is a *combinational* ready that depends on the source.
- **F3** `adc_ready_o` low ⇒ the FIFO is not read; FIFO count ≤ 16 always; and no sample is dropped
  without `adc_overrun_o` being set in the same cycle.
- **F4** `error_code_o` never returns to 0 without `rst_ni`, and the first code latches (no later
  code overwrites an earlier one).
- **F5** after reset, `busy_o == 0 && error_code_o == 0 && rqc_ready_o == 0 && out_valid_o == 0`, and
  every reachable state has a path back to idle (no deadlock, which rung 3 cannot see).
- **F6** the invariant that makes the datapath right: at any point during a visit, accumulator
  column *c* equals `Σ_{rows consumed so far} act[r]·w[r][c]` — stated over a symbolic K spanning
  **two** row-tiles so the row-tile accumulation path is exercised, and with a ghost model that
  saturates in the same place. This is the property that catches an overwrite-instead-of-accumulate
  bug in the hardware twin of `TileMap.run`, and the one that proves the saturation logic rather than
  observing it on vectors.
*Exit criterion:* F1–F5 proven unbounded; F6 proven unbounded at `ROWS=COLS=2` and to a stated depth
at `ROWS=COLS=32` with the bound justified (state the reachable-state argument, do not hand-wave
"depth 40 was enough"). F6 must be run twice: once with saturation disabled (proving the plain
summation), once enabled (proving the rail).
*Proves:* absence of classes of bug — deadlock, protocol violation, silent sample loss, an
unlatchable error — over **all** reachable states, which no amount of simulation does.
*Cannot prove:* that the properties are the right ones. Formal verification proves `spec ⇒
implementation`; a missing property is invisible, and F6 written against a ghost model that shares a
bug with the RTL proves nothing. It also says nothing about timing or about the parts of the design
outside the proof boundary (DRAM, the host, the analog side).

### Rung 6 — Synthesis and timing on a real FPGA part
*Tool:* Vivado (Xilinx) or Quartus (Intel), on a named part with a named speed grade; for a
vendor-neutral pre-check, Yosys with a liberty file that **prices flip-flops**.
*Artifact:* `raw_data/phase5/e_fpga_impl.json` — part, speed grade, utilisation (LUT/FF/DSP/BRAM),
WNS, Fmax, and the post-route cycle count re-measured on hardware.
*Pass criterion:* (a) the synthesis log contains no `Warning: Latch inferred` and no unintended
combinational loop; (b) utilisation matches a count predicted **before** synthesis — accumulator
flops `COLS×ACC_BITS` = 1,024, requant coefficients `COLS×(32+7)` = 1,248, weight store
`2×ROWS×COLS×WEIGHT_BITS` = 16,384 bits mapped to BRAM, DSP count = 32 (one 32×31 multiply per
column); a 20-bit accumulator would show up as exactly `32 × 12 = 384` fewer flops than predicted,
which is why the predicted number is written down first; (c) no barrel shifter inferred for the
variable shift beyond the intended one; (d) post-route timing closed at the target clock with WNS
≥ 0; (e) the post-route `cycle_count_o` still equals rung 3's number — placement must not change
behaviour, and if it does, rung 3's passing result was an artifact of the simulator.
*Proves:* the design is buildable on a real fabric, what it costs in real resources, and what clock
it actually achieves — all of which are absent from every model in the repository.
*Cannot prove:* **anything about the analog datapath, and nothing about an ASIC.** An FPGA timing
closure is a fact about LUTs and programmable routing, and it does not transfer to a standard-cell
ASIC by any scaling argument (different cells, different wires, different clock distribution). The
DSP-slice multiplier in particular has no ASIC counterpart at that cost. Fmax here is a *floor on
what the fabric can do*, not a prediction of silicon.


---

## 4. What an FPGA can and cannot prove

An FPGA is a fixed fabric of look-up tables, carry chains, block RAM and DSP slices, connected by
pre-fabricated programmable routing, built in a digital CMOS process. It has no analog devices, no
charge-domain computation, no custom cells, and no transistor-level control. That single sentence
determines every row below.

### 4.1 CAN prove

| claim | why an FPGA can settle it |
|---|---|
| **Digital bit-exactness** | A LUT implements an arbitrary boolean function exactly, and a carry chain implements integer addition exactly. There is no error mechanism between the RTL and the arithmetic — integer results are exact by construction, not by tolerance. So "does this RTL compute what `simulator/digital` computes" is a question an FPGA answers with certainty. |
| **Real cycle counts** | Programmable routing has real, extracted delay, so a placed design's cycle count and its achievable clock are physical facts about that fabric. The cycle model is *relative* (`docs/digital_cim.md` §11: "not extracted timings"), and an FPGA replaces a modelled serialisation with a measured one. |
| **Relative digital energy** | Two RTL variants on the same fabric, same clock, same activity can be compared as a ratio with a real power measurement. The *ratio* (parallel vs bit-serial, 4 PEs vs 2) is meaningful even though the absolute number is not. |
| **KV paging under real timing** | A real memory controller and real DRAM are attached. Page misses, refresh stalls, and row-buffer conflicts are actual events, and the question "do the generated tokens change" has a real answer. |
| **The 4-vs-2-chip SerDes crossover** | Real transceivers, real serialisation, real BER, real latency. `norn/interconnect/noc.py:SerDesConfig` and `norn/core/architecture.py:serdes_bw_bytes_per_s = 100e9` are assumptions today; an FPGA with real links turns them into measurements. |

### 4.2 CANNOT prove

| claim | why an FPGA physically cannot settle it |
|---|---|
| **Analog crossbar accuracy** | There is no crossbar. An FPGA has no conductance, no Ohm's law summation, no sneak paths. Accuracy is a property of a resistor/ReRAM array's I-V behaviour. Putting an ADC model in RTL tests the *model*, and a model cannot validate a model — this is why `simulator/digital/backend.py` sets `adc_conversions += 0` with the comment "would be a modelling error". |
| **Device variation** | LUTs are digital and nominally identical; there is no σ, no random dopant fluctuation, no conductance spread across cells. No duration of FPGA runtime produces a variation statistic, because the quantity does not exist on the fabric. `tests/physical/test_variation.py` (5 test functions, 7 collected cases) can only test the *model* of variation. |
| **Converter energy** | There is no ADC or DAC on the fabric. SAR converter energy is set by capacitor matching, comparator noise and settling — physical quantities with no FPGA counterpart. `norn/core/energy.py:adc_energy(bits) = fom_adc * 2**bits` stays an assumption. |
| **IR drop** | The FPGA's power delivery network is designed for its own uniform fabric. It says nothing about a crossbar's row/column wire resistance carrying an analog read current, where drop is a function of the *data* and scales with array size. |
| **Drift** | Drift is time-dependent physical relaxation of a programmed conductance, driven by defect migration. Nothing in an FPGA drifts. A test that "runs for a week" measures the FPGA's thermal stability, not the array's. |

**The asymmetry that matters for the GO/NO-GO:** every row in 4.1 is a *digital* question, and every
row in 4.2 is the *entire* analog premise of the architecture. An FPGA program can therefore confirm
that the digital half is correct and fast, and cannot contribute one data point to whether the
analog half works. This is the same conclusion `FINAL_ARCHITECTURE_DECISION.md` §11 reaches when it
says the correct first spend is a 128×256 tile MPW in silicon, not a bigger FPGA.

---

## 5. Verdict

**CONDITIONAL GO for a digital-only FPGA prototype. NO-GO for any FPGA claim about the analog
datapath.**

The condition is concrete and comes from the table in §1: three blocks are ABSENT — valid/ready
handshake, reset, error handling — one more is SPEC-ONLY (buffering), and nine are NEEDS-REWRITE.
The readiness score that follows from those verdicts is **0.1385** (§6). Those thirteen are not research
questions; they are unspecified behaviour that whoever writes the RTL will invent. If they invent it
differently from the golden model, rung 3 fails for reasons that have nothing to do with the
architecture, and the FPGA result becomes unfalsifiable.

**The single biggest gap, stated once:** there is no wire-level contract. Not a handshake, not a
reset contract, not an error contract — the three ABSENT blocks are one missing page, and until it
exists nobody can say what "the tile computes the same thing as the model" even means at a port. The
accumulator width, which is the question the brief leads with, is the *one* thing the model already
answers completely (§2.5, §2.5.1): 32 bits covers `K ≤ 131,072` at INT8×INT8, and the tile pass needs
20 at K=512 INT8×INT4. Correctness of the register is not the risk; the risk is that the RTL and the
model disagree about when a beat is transferred.

Order of work that follows:

1. **Specify the three ABSENT blocks** in the software model first — a small `norn.digital.protocol`
   with a testable valid/ready checker, a reset contract, and an error-code enum — so the RTL has
   something to be wrong against. This is cheap and it is the highest-value item in this document.
   The three are one page each; the specification in §2.2, §2.8 and §2.9 of this document is the
   draft of exactly that page, and it is written to be lifted into code.
2. **Give buffering a depth** — the five depths in §2.3.1 are derived from numbers that already
   exist in the model, so this is transcription, not design. Until it is in the model, the
   SPEC-ONLY verdict is the honest one, because `double_buffered` is a boolean and `max(compute,
   load)` silently assumes infinite prefetch.
3. **Resolve the accumulator clip policy** (§2.9) — one line of code or one line of spec, but it must
   be decided before the debug port is built, because the debug port is defined as matching it.
4. **Expose `bit_serial_group` in `DigitalConfig`** so the bit-serial path is reachable from the
   pipeline and rung 3 can cover it.
5. Then rungs 1–3, which need no hardware: golden vectors, Verilator, a priced-liberty Yosys run.

What the FPGA buys, if those are done: a real cycle count against a model that currently admits it
has none, a real Fmax, a real relative digital energy, real KV paging, and the 4-vs-2-chip crossover.
What it does not buy, and must never be cited as buying: one fact about the crossbar.

---

## 6. The readiness score, and what it is worth

`e_readiness.json:readiness_score` is a single number computed from the table in §1, not from prose:

| verdict | weight | count | contribution |
|---|---|---|---|
| READY | 1.00 | 0 | 0.00 |
| NEEDS-REWRITE | 0.40 | 9 | 3.60 |
| SPEC-ONLY | 0.15 | 1 | 0.15 |
| ABSENT | 0.00 | 3 | 0.00 |
| **earned** | | 13 | **3.75** |
| weighted block score = 3.75 / 13 | | | **0.2885** |
| cross-cutting penalties: `no_protocol_vocabulary`, `no_reset_model`, `no_inband_error` at 0.05 each | | 3 | **−0.15** |
| **score** | | | **0.1385** |

The cross-cutting penalties exist because those three facts are not *one block's* problem — they
apply to every instantiation of every block, so a table that scored them once would understate them.
`headroom_note` in the same JSON states the ordering that matters: the accumulator is **not** the
binding constraint (32 bits covers K ≤ 131,072 at INT8×INT8); the missing handshake, reset and error
contract is what stops a tile being instantiated at all.

What the score is not: it is not an estimate of effort, not a percentage of "FPGA readiness" in any
physical sense, and not comparable to any other project's number. The weights are a judgement — this
document's judgement — and they are in the JSON so a reader can disagree with the weights and
recompute rather than disagree with a black box. It cannot be moved by adding tests or prose: it moves
only when a block changes verdict or one of the three cross-cutting facts stops being true, which is
the property that makes it worth recording at all. A score that went up because someone wrote more
tests would be worse than no score.

`/home/meth/norn/py scripts/phase5/agent_e_readiness.py` recomputes it from the tree, so the number in
this document is a *citation*, and the file is the authority.
