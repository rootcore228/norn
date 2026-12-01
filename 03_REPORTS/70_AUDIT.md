# Phase 5 — Independent Audit (Agent D)

**Status: SIMULATED / ESTIMATED / ASSUMED. No measurement anywhere.**

There is no power meter on this machine and no silicon to attach one to. Every
joule in this project is a number produced by our own model. This document is
itself arithmetic: it re-derives other agents' numbers by methods that do not
import their code, and reports where the numbers and the prose disagree.

**Mandate.** Refute, not confirm. A claim is only recorded as CONFIRMED when an
independent calculation reproduced it; everything else is REFUTED or UNVERIFIED,
and UNVERIFIED always says what blocked it.

**What is new here versus the coordinator's earlier draft of this file.** That
draft (245 lines, mtime 16:11, written by the coordinator) adjudicated an
*earlier* Agent D audit. Its S1–S10 self-audit and its §4 accounting-convention
finding are reproduced below as **claims under test**; I re-derived the
convention numbers (3.619× / 1.508× / 1.404×) from my own chain and they are
**CONFIRMED to four decimal places**. Its cross-cutting table is **not** fully
confirmed: see D04, which falsifies its line "premise test forbids the literal
`measured` in energy paths".

**Method note.** My energy chain (`scripts/phase5/audit_energy_chain.py`) does
not import `agent4_energy.py`. It re-implements the preset algebra, tile
algebra, cell-area law, converter law and static law from the published
formulas. It inverts exactly three inputs, all declared in
`d_energy_chain.json["inverted_inputs"]`: per-cell conduction energy
(2.588495872000001e-15 J), the RC settling time from the `TileGeometry` law
(5.767168e-09 s), and the converter conversion time (6.4e-10 s). Everything else
is derived. Against `a4_energy.json` it reproduces **all three architectures at
llama-7b/batch1/ctx2048 to 0.000e+00 relative error, component by component**
(`d_reconcile.json`). That is the baseline of trust: the *arithmetic* is right,
and every defect below is about *interpretation, constants, or prose*.

---

## 1. Defect table

Severity follows the brief: CRITICAL = invalidates a conclusion in a shipped
report, or claims measured energy; HIGH = moves a headline number by more than
the claimed margin; MEDIUM = wrong number or unimplemented contract with no
shipped conclusion depending on it; LOW = honesty/clarity.

| id | sev | file:line | claim | what I did | expected | actual | impact | fix | test |
|---|---|---|---|---|---|---|---|---|---|
| **D01** | **CRITICAL** | `phase4/scripts/agent4_energy.py:690-706` vs `scripts/phase5/coordinator_memory_area.py:52-101` vs `norn/core/architecture.py:164-166` | "does the 7B INT8 array fit one 858 mm² reticle?" | Recomputing both area laws at identical `params=6,738,149,376`, `bits=8` | one answer | **two opposite answers**: 517.5 mm² (fits) under agent4's 20 nm/12F²/×2.0 law; 912.9 mm² (does not fit) under memory_area's 28 nm 1T1R 6F²×2.2 +12.5% ECC law; a third periphery constant (×6.0) exists in `architecture.py` | The die-fit verdict that decides ENERGY_AUDIT.md's "CONDITIONAL PASS at 7B" depends on which of the coordinator's own scripts you read; the disagreement is **1.76×**, larger than any margin in the report | One area law in one module, imported by both scripts; sweep node/F²/periphery explicitly rather than hardcoding two incompatible sets | `test_D01_two_area_laws_give_opposite_die_fit_verdicts`, `test_D01b_three_different_periphery_constants_in_one_project` |
| **D02** | **CRITICAL** | `scripts/phase5/coordinator_precision_frontier.py:61-66`; `reports/phase5/ENERGY_AUDIT.md:150-161` | "INT8 raises the 7B ratio +0.844 to 2.227, the strongest single piece of evidence for the architecture" | Swept `analog_devices_per_weight` ∈ {2,4,8,16} at INT8 with my chain | the headline at a device count that can represent 8 bits | The headline uses **dev=2**, and the coordinator's own `device_note["2"]` says *"one differential pair, ~16 levels (4-bit only; 8-bit needs 256 levels, undemonstrated)"*. At the coherent dev=16 the INT8 ratio is **1.2607 — worse than INT4's 1.3829** — and does not fit (1130 mm²). Monotone collapse: 2.2268 / 2.0071 / 1.6763 / 1.2607 for dev 2/4/8/16. **The device count also degrades the INT4 arm**: 1.3829 / 1.2478 / 1.0438 / 0.7866. So at dev=16 *both* encodings fail Gate 3, and the whole 7B result is a property of the dev=2 assumption rather than of the encoding | **The §4 conclusion reverses under the model's own device semantics.** The "+0.844" is a statement about leaving the array at 4-bit resolution while widening the *digital* NVM copy | Report INT8 across the full dev sweep; state that the INT8 advantage requires 8 devices/weight and that at 8–16 devices it disappears | `test_D02_int8_headline_uses_a_device_count_its_own_note_calls_4bit`, `test_D02b_int8_advantage_reverses_at_a_coherent_device_count`, `test_D02c_device_count_degrades_both_precisions_not_only_int8` |
| **D04** | **CRITICAL** | `reports/phase5/ENERGY_AUDIT.md:241` | "**It is measured, not assumed, to cost ~1% of total energy**" | Line-by-line grep of the report for `measured`; searched Phase-2/4 reports for the 1% figure | no energy claim labelled measured, and a traceable source for ~1% | An energy claim is called *measured* in a project with zero measured energy, contradicting the same document's line 6 ("Nothing here is measured") and `coordinator_energy_audit.py:18`. The "~1%" also appears in **no** Phase-2/4 report; the nearest statements are `<1%` for the crossbar alone (`04_GATE3_FULL_SYSTEM_ENERGY.md:525,750`) | Provenance integrity; the project's own premise test cannot catch it because `test_project_premises.py:279` only scans `*.py` for `'"measured"'` beside `add(`/`provenance=` | Delete "measured", cite the Phase-4 line that actually exists, or label the 1% as ASSUMED | `test_D04_energy_audit_calls_a_one_percent_energy_share_measured`, `test_D04b_no_artifact_claims_measured_energy` |
| **D03** | **HIGH** | `phase4/scripts/agent4_energy.py:293` (`sram_mm2_per_mb: float = 1.0`); `reports/phase5/ENERGY_AUDIT.md:186-190` | "holding KV on chip changes the ratio to 2.197 (716 mm²)" | Swept SRAM density from the model's 1.0 mm²/MB down to a real 28 nm 6T bitcell (6·0.028² µm²/bit = 0.0376 mm²/MB, **26× denser**) | headline robust to the density assumption | 2.1973 at 1.0 → **1.9069 at 0.0376**; area 716.1 → 457.8 mm²; hybrid leakage 35.81 → 22.89 W; baseline total 54.08 → 32.57 mJ. Span **0.290**, i.e. 15% of the headline | The KV fix is real but its *magnitude* is inflated by a 26×-pessimistic SRAM density; the span is larger than any margin the report relies on. Direction survives (even at zero SRAM area the on-chip ratio is 1.890 vs 1.383 spilled) | Sweep `sram_mm2_per_mb` in the report; quote the range [1.91, 2.20], not the single 2.197 | `test_D03_kv_onchip_headline_moves_015_when_sram_density_is_defensible` |
| **D05** | **HIGH** | `reports/phase5/ENERGY_AUDIT.md:225-233` (§6 table) | "1.0× needs R≥15; 1.25× R≥27; 1.5× R≥45; 2.0× R≥256 at 50 µW or R≥45 at 10 µW" | Swept **every integer share 1..600** with my chain at 50 µW and 10 µW, requiring ratio≥target **and** area≤858 | the four rows to state the true minimum | **All four rows wrong.** 1.0× → **16** (R=15 gives 0.9816, fails); 1.25× → **26** (1.2733); 1.5× → **43** (1.5131); 2.0× → **512 at 50 µW** (R=256 gives 1.9791, fails) and **64 at 10 µW** (R=45 gives 1.9550, fails). The two rows that are wrong pessimistically and optimistically both come from sampling the grid instead of solving | The "engineering conclusion unchanged" defence is true for 1.25–1.5× but **false for 2.0×**, where the report's stated operating point cannot reach the target | Report first-share-from-bisection, not smallest sampled grid point; quote the piecewise-constant nature of the ratio | `test_D05_frontier_table_rows_refuted_individually`, `test_D05b_frontier_artifact_minimum_is_a_grid_artefact`, `test_D05c_ratio_is_piecewise_constant_in_share_not_interpolable`, `test_D05d_frontier_latency_caveat_is_not_reproducible` |
| **D06** | **HIGH** | `phase4/scripts/agent4_energy.py:307` (`dram_bit_j: float = 5.0e-12`) | implied: DRAM at 5 pJ/bit | Compared with `norn/core/energy.py:124` (`e_dram_bit = 640.0e-12/32` = 20 pJ/bit, commented "20 pJ/bit"); re-ran both arms at both constants | consistency with the project's own table | **4× low.** At 20 pJ/bit the ratio moves 1.3829 → **1.1934** (−13.7%), because an identical **32.2280 mJ** is added to each arm (`kv_read_j` identical in both arms, 0.010737 J) | The Phase-4 headline 1.383 is **optimistic**; the corrected value weakens Gate 3 at 7B | Fix the constant; regenerate `a4_energy.json`. Note this makes the architecture look *worse*, which is why the earlier "2.3622×" reading (correction applied to one arm) was wrong | `test_D06_dram_bit_constant_is_four_times_low`, `test_D06b_correcting_dram_moves_the_ratio_down_not_up` |
| **D07** | **MEDIUM** | `scripts/phase5/agent_a_quant.py:74-93` (`pack_fixed`) | docstring: "packed MSB-first, exactly like a hardware shift register filling a byte from the top" | Called `pack_fixed` directly at widths 8/16/32 | `0x1234` at 16 bits → `'1234'` | `'3412'` (little-endian); `0x12345678` at 32 → `'78563412'`. The `width==16` and `width==32` fast paths return `astype("<u2"/"<u4").tobytes()` while the general path uses `np.packbits(bitorder="big")` | **No shipped artifact is corrupted** — the codec only uses widths 1/4/6/8, and `unpack_fixed` carries the same asymmetry so round-trip holds. But `idx_bits = ceil(log2(cols))` reaches 16 for a 65,536-wide layer and would then silently emit non-conforming bytes | Delete the 16/32 fast paths, or make them big-endian; assert the docstring's contract | `test_D07_pack_fixed_16_and_32_bit_paths_are_little_endian` |
| **D08** | **MEDIUM** | `scripts/phase5/agent_a_quant.py` `fmt_stats` (SQNR) | frozen contract `phase4/CONTRACT.md:83-93`: `"inf"` / `"-inf"` / `"undefined_0_0"`, "never silently clamp" | Ran all-zero tensors through two codecs and read the return | `"undefined_0_0"` when ref²=0 and err²=0; `"-inf"` when ref²=0 and err²>0 | Code implements only `10*log10(ref2/err2) if err2>0 else "inf"`: the both-zero case returns **`"inf"`** (wrong sentinel) and the ref-zero/err-positive case raises **`ValueError: math domain error`** (no sentinel at all). `per_module` also emits float `math.inf` where the contract demands the string | No shipped number is wrong (FFN weights are never all-zero), but the contract is unimplemented and untested | Implement all three sentinels in one helper; test each | `test_D08_sqnr_contract_edge_cases_unimplemented` |
| **D09** | **MEDIUM** | `scripts/phase5/agent_a_quant.py:1223-1270` (`derive_tau`) | "tau = 0.0326, promotable_block_fraction_at_4p5 = 0.0, rate_constraint_binding = true" | Recomputed per-block INT4 NRMSE over **all 9,805,824 FFN blocks** from the frozen checkpoint, independently of the codec | the two outputs to be mutually consistent | **They are not.** min per-block NRMSE is **0.042856**, so tau = 0.0326 sits below *every block in the model* → the format promotes **100.0%**. Meanwhile the rate rule says **0%** are affordable. Both come from the same function. Also: the fitted model reproduces neither fit point (1.1567 vs 1.164; 1.1228 vs 1.117), the target NRMSE (0.0653) lies *below both* fit NRMSEs so the 1.05× claim is an extrapolation, and with 2 points and 1 parameter there are **0 residual degrees of freedom** (unfalsifiable). Promotion sweep: tau 0.10→42.9% (6.22 b/w), 0.12→12.7% (5.01 b/w), 0.15→1.8% (4.57 b/w) — **no tau that keeps the claimed quality fits a 4.5 b/w budget**, and the honest conclusion is that a mixed format cannot meet it | The derivation should have reported "no affordable tau exists" instead of emitting a tau that promotes everything | Make `derive_tau` fail when its own tau promotes more than the affordable fraction; report the b/w it actually implies | `test_D09_tau_promotes_every_block_while_rate_says_zero_are_affordable` |
| **D10** | **LOW** | `raw_data/phase5/a_formats.json` (14:49 version); `agent_a_quant.py:567-660` | `F_mixed_block` is a "mixed" INT4/INT8 format | Compared its packed payload to plain `P_int8_g32` tensor by tensor | at least some blocks at 4 bits | `int8_block_frac = 1.0`; **0 of 72 tensors differ** from plain INT8 g32; 8.5316 b/w = 8 (code) + 0.5 (scale) + 0.03125 (flag). The 1-bit flag is pure overhead when nothing is INT4 | Calling it "mixed" is misleading; it is INT8 with 0.03 b/w of dead flag | Rename, or report `int8_block_frac` in the same sentence as the name | `test_D10_mixed_format_is_bit_identical_to_int8_group32` |
| **D11** | **LOW** | `agent_a_quant.py` `OutlierAware`, `LloydGroup` | round-trip is exact | Ran 15 formats × 8 adversarial tensors with reference decoders written from the docstrings | exact and idempotent | **Exact: max reference-decode error 0.0 across all 120 cases** (negatives, zeros, extremes, pow2 all correct; sign extension correct). But **11 cases are not idempotent** under re-encode (`G_outlier_k2/k4/k8` up to 0.2461 drift; `P_lloyd_g32` on zeros 6.27e-05). `A_uniform_g128` **never ran at all** — 8/8 cases raised "64 not divisible by group 128" | No shipped pipeline is affected (one quantise→decode→forward is exact), but the formats are not projections, so reload-and-resave drifts | Give the outlier formats a fixed point; add a 128-wide test tensor | `test_D11_outlier_and_lloyd_formats_drift_under_reencode`, `test_D07b_uniform_g128_was_never_round_trip_tested` |
| **D12** | **LOW** | `reports/phase5/INDEPENDENT_AUDIT.md:218-228` (coordinator's draft) | "100 tests, all passing" | Counted `^def test_` in every file under `tests/phase5/` | the whole suite | **218 test functions across 10 files** at audit time (Agent A's file grew 25 → 29 while I audited, so the total moves). The "100" is a 5-file subset that omits `test_agent_a_quant` 29, `test_agent_c_energy` 35, `test_a_aggregate` 11, `test_supporting_scripts` 14. Also Agent E shipped **41** tests, not the 31 the brief claims | The suite is bigger than reported, not smaller — but the number is presented as the suite and is not | State the file list the count covers | `test_P4_report_test_count_is_a_subset_of_the_suite` |
| **D13** | **LOW** | `scripts/phase5/coordinator_energy_audit.py:64` | `component_table()` is an independent re-implementation used by the audit | `grep -rn "component_table("` across `scripts/phase5/` | called at least once | **Defined and never called.** The only occurrence of the name in Phase 5 is its own `def` | The "independent re-implementation" in that script has never run; the audit's independent check is external (mine) | Wire it in or delete it | `test_P4_component_table_is_dead_code` |
| **D14** | **LOW** | `phase4/scripts/agent4_energy.py:1474-1506` | the JSON's `verdict` fields report a Gate-3 outcome | Read `run_gate3` | a value derived from `total_ratio` | `"FAIL"` and `"PASS"` are **string literals** sitting next to the computed ratio; the derivation exists separately as `"passes_gate3": bool(tot >= GATE3_THRESHOLD)` (line 1084). Also `overall` hardcodes "PASS for the bit-serial encoding only" | Anyone reading `verdict` instead of `passes_gate3` gets an assertion, not a result | Emit `passes_gate3` only | `test_P4_gate3_verdict_fields_are_string_literals_not_derivations` |
| **D15** | **LOW** | `raw_data/phase5/a_fp32_baseline.json` vs `phase4/raw_data/a2_baseline.json` | the Phase-5 fp32 baseline is the Phase-4 one | Compared per-window mean NLL elementwise, 20 windows | bit-identical | PPL 19.31884134083508 vs 19.319852919607456; **max \|ΔNLL\| = 5.68e-05**, a uniform offset. Below the codec's own 1e-4 `SystemExit` guard | Every Phase-5 ratio uses a denominator 5.2e-05 different from Phase 4's; 300× below the smallest claimed effect, so no verdict moves | Pin the load path (bf16 vs fp32) or raise the guard's strictness | `test_P4_single_fp32_baseline_per_window_set` |
| **D16** | **LOW** | `raw_data/phase5/a_formats.jsonl`; `a_formats.json` | "results are flushed as they land" | Watched the files while Agent A edited them | a JSONL row per landed result | `a_formats.jsonl` was **0 bytes**, later 4,331 B/20 lines, later **absent**; `F_mixed_block`/`F_mixed_int46` were present in `stats` at 15:50 and gone by 16:17; `tau` shifted in the 6th decimal between 14:49 and 16:17 | A crash mid-run loses the per-row detail; any audit of Agent A must be timestamped | Write the JSONL and the JSON from the same append-only log | (documented; no test can pin a file that moves) |

**Counts: 3 CRITICAL, 3 HIGH, 3 MEDIUM, 7 LOW (16 defects).**

### D05 in full

Full sweep (`d_frontier.json["per_static"]`), every integer share 1..600, requiring
ratio ≥ target **and** area ≤ 858 mm², at llama-7b/batch1/ctx2048/INT4/R-dev2:

| converter bias | 1.0× | 1.25× | 1.5× | 2.0× | max ratio reachable |
|---|---:|---:|---:|---:|---:|
| 10 µW/6-bit | 13 | 13 | 13 | **64** | 2.0952 |
| 20 µW/6-bit | 13 | 13 | 18 | 128 | 2.0816 |
| **50 µW/6-bit** (model default) | **16** | **26** | **43** | **512** | 2.0420 |
| 100 µW/6-bit | 32 | 52 | 86 | *never* | 1.9791 |
| 200 µW/6-bit | 64 | 103 | 171 | *never* | 1.8643 |

At 100 µW and 200 µW **no share reaches 2.0×**, so the report's "2.0× is met"
claim is false over most of the bias range it itself declares as plausible.

The same row also says "latency rises to 6.6 µs/tile" at 1:256. I could not
reproduce that anywhere: `t_matvec = t_settle + R·t_conv` is **0.170 µs** at
R=256 and 0.333 µs at R=512 (t_settle 5.767 ns, t_conv 0.64 ns). Reaching 6.6 µs
needs R ≈ 10,300. Consistently, `tokens_per_s` is **1193.2 at every share from 8
to 4096** — the model shows no latency cost of sharing anywhere in the range the
report discusses. The caveat is not merely the wrong number; there is no latency
effect at 1:256 for it to describe. (The effect is real but far outside the
swept range: throughput first drops at R ≈ 16,384.)


---

## 2. Verdict table

### Part 1 — the coordinator's energy chain

| claim | verdict | method used | evidence |
|---|---|---|---|
| **1a.** `leakage_w` already includes converter bias (22.3836 = 8.8668 logic + 13.5168 converter) | **CONFIRMED** | Re-derived both terms from the published laws: `logic = 0.05 W/mm² × (447.6729 − 270.336) mm²`, `converter = 270,336 × 50 µW`; summed and compared to the artifact | `d_claims.json["c1"]`; `norn/energy/leakage.py` `StaticPower.total_w = logic + converter`; `a4_energy.json` `leakage_w = 22.3836444672`, residual **0.0** |
| **1b.** the double-count was fixed **in the shipped artifact**, not just a comment | **CONFIRMED** | Read `coord_energy_audit.json["static_split_uj"]` and checked `static_j == leakage_w × duration` holds on the value as shipped | `coord_energy_audit.json`; `d_claims.json["c1"]["static_equals_power_times_duration"] = true`. A double count would give 35.90 W → 30.087 mJ static instead of the shipped 18.759 mJ |
| **2.** Gate 3 was computed at `weight_bits = 4` | **CONFIRMED** | Read `EnergyParams.weight_bits` default; grepped every call site in `agent4_energy.py` for an override; independently computed `weight_read_j` at 4 and 8 bits and compared to the artifact | Default `4` at `agent4_energy.py:229`; `run_gate3` (L1453-1507) calls `compare(...)` with `REALISTIC` and never overrides; my 4-bit value 8258.84672 µJ **equals** the artifact, 8-bit would be 16517.69344 µJ. `a4_energy.json["parameters"]["weight_bits"] = 4` |
| **3a.** INT8 raises the 7B ratio from 1.383 to 2.227 (Δ = +0.844) | **CONFIRMED arithmetically** | Re-ran both arms at 4 and 8 bits with my chain | Δ = 0.8439150362724934 exactly (`d_claims.json["c3"]`); matches `coord_precision_frontier.json` |
| **3b.** *which terms move* | **CONFIRMED, and the stated mechanism is misleading** | Decomposed both arms term by term | Digital arm +76.25 mJ: **static 25.30 → 93.28 mJ (+89.1% of the change)**, weight_read 8.26 → 16.52 mJ (+10.8%), interconnect 15.8 → 31.5 µJ. NVM area doubles 263.5 → 522.3 mm², so leakage doubles 13.18 → 26.11 W. Hybrid arm +21.77 mJ: weight_read 2848.19 → 5696.39 µJ, interconnect 15.77 → 31.50 µJ, and **dac 3.2112 / adc 27.6824 / crossbar 11.4649 / tia 5.5427 / accumulate 282.4077 / digital_mac 168.9256 / controller 35.7048 all unchanged to 15 significant digits**; area 447.7 → 535.2 mm² (the residual attention/lm_head tensors that stay in NVM), leakage 22.38 → 26.76 W |
| **3c.** does +0.844 survive if the analog array's area grows too? | **CONFIRMED it survives, REFUTED that area growth is an issue** | Recomputed `n_tiles`, `phys_cells`, `n_converters` at 4 and 8 bits | **The analog array does not grow with weight_bits at all**: `n_tiles` 16,896 both; converter area 270.336 mm² both; `n_converters` 270,336 both. All +87.5 mm² of hybrid growth is NVM. So the "+0.844" is sound arithmetic — but its *interpretation* fails on D02, not on area |
| **4a.** KV = 268.4 MB > 200 MB at 7B/batch1/ctx2048/INT4 | **CONFIRMED** | `2 × 32 layers × 32 kv_heads × 128 head_dim × 2048 × 1 × 4 / 8` | **268,435,456.0 B = 268.435456 MB**; excess 68.435 MB; per-token 131,072 B; max ctx under budget 1525.88; ctx4096 = 536.87 MB (`d_energy_chain.json["kv_arithmetic"]`) |
| **4b.** holding KV on chip gives 2.1973 at 716.1 mm² | **CONFIRMED arithmetically, weakened by D03** | Re-ran with `kv_budget` raised to cover the cache | 54.0843 / 24.6141 = **2.197286786354786**, area **716.1083453440001 mm²** — exact match to `coord_kv_placement.json`. But with a real SRAM bitcell it is 1.9069 (D03) |
| **4c.** at ctx 4096 on-chip, area exceeds 858 mm² | **CONFIRMED** | Same chain at ctx 4096 | **984.54 mm²** > 858 (`ENERGY_AUDIT.md` says 985 ✓) |
| **4d.** the mechanism is "KV eviction caused the 1.383" | **CONFIRMED but incomplete** | Decomposed which arm moved | The on-chip ratio rises for **two** reasons: the **baseline gets worse** (+8.58 mJ — it must now carry 268.4 mm² of KV SRAM and its leakage) and the **hybrid gets better** (−8.29 mJ). Both areas grow by exactly 268.4 mm². A fix that only credits the hybrid with the saving would overstate it |
| **5a.** "ADC FoM is irrelevant, 0.7% over 100×" | **REFUTED as stated** | Swept `fom_adc_j` over 5e-15 … 5e-11 (10,000×) and over the coordinator's own 100× window | Over 100× the swing is **0.84%** (1.38396 → 1.37229) — close enough to "0.7%". Over 10,000× the ratio falls to **0.58555**, a **58%** swing. `fom_adc_j` enters **three** places, not one: `adc_j`; `t_conv = FoM·2^b/adc_power_w` → TIA energy (5.04 → 558.64 µJ); and analog latency → `static_j` (duration 838.07 → 1579.52 µs). The invariance is **empirical at 100×, not structural** |
| **5b.** `converter_static_w` does **not** depend on `fom_adc_j` | **CONFIRMED** | Read `adc_energy_j`, `static_power_w`, `converter_static_w_each`; swept FoM and re-read the static terms | `conv_w = 13.5168 W` and `leak_w = 22.3836444672 W` **identical to 12 dp** at all five FoM values; `area_mm2` constant 447.67288934400005. Only `adc_j`, `tia_j` and `duration` move |
| **6a.** sharing does not change the number of conversions → dynamic ADC energy is invariant | **CONFIRMED** | Swept share 1/8/32/128/512 with my chain | `adc_j` = 0.027682 mJ at every share, invariant to 12 dp, because `agent4_energy.py:881` charges `tc.cols × e_adc_conv × n_conv_per_col` — **columns, not converters** |
| **6b.** sharing does cut converter count, area and static bias | **CONFIRMED** | Same sweep | `n_converters` 8,650,752 → 16,896 (512×), `conv_w` 432.538 → 0.845 W, area 8828.1 → 194.2 mm². A claim that sharing saves *dynamic* energy would be false and none is made |
| **7a.** `min_R_pass_and_fit_7b == 45` | **REFUTED** | Exhaustive integer sweep of share 1…600 at 50 µW/6-bit, requiring ratio≥1.5 **and** area≤858 | True first share is **43** (ratio 1.51312, area 380.09). Shares 40–42 give 1.47832 (fail); 43–46 give the identical 1.51312 because `n_converters = int(n_tiles·ceil(cols/share))` makes the ratio **piecewise constant**. 45 is merely the smallest *sampled* point in `SHARES=[8,16,32,45,64,96,128,256]` — the artifact value is a grid artefact |
| **7b.** the die-fit arithmetic is the same one `coordinator_memory_area.py` uses "in the other direction" | **REFUTED — CRITICAL (D01)** | Reimplemented both laws at identical params/bits/reticle | **Different laws.** agent4: 20 nm, 12F², ×2.0 periphery, 1 device/bit, over `stored_params` 6,738,149,376. memory_area: 28 nm, 4–10F², ×1.6–2.6 periphery, +1%/12.5% ECC, over *rounded* 7e9/13e9/100e9 params. At 7B INT8 they give 517.5 mm² (fits) and 912.9 mm² (does not fit). `norn/core/architecture.py` adds a **third** periphery constant (×6.0) |

### Part 2 — Agent E's FPGA readiness

| claim | verdict | method used | evidence |
|---|---|---|---|
| "1 READY, 9 NEEDS WORK, 3 MISSING" (as given to me) | **REFUTED (the brief's numbers)** | Read `e_readiness.json["counts"]` and the report | Shipped artifact: **0 READY, 9 NEEDS-REWRITE, 1 SPEC-ONLY, 3 ABSENT** = 13 blocks. The report explicitly documents that an earlier draft marked *tiling* READY and retracted it |
| the classification is computed from the repo, not asserted | **CONFIRMED** | Read `agent_e_readiness.py` status rules; re-grepped the tree for each ABSENT/SPEC-ONLY block's evidence | Buffering is SPEC-ONLY because `double_buffered` exists as a `PeConfig` bool but `\bfifo\b|watermark|fill_level|buffer_depth` occur **0** times in `norn/digital/`. The three ABSENT blocks have `tests == 0` and `software_present` falsy. Test counts are re-counted from AST by `test_test_counts_come_from_files_that_exist` |
| handshake/reset/error occur **zero** times in `norn/digital/*.py` + `simulator/digital/*.py` | **CONFIRMED** | My own grep with `\b` word boundaries, independent of their payload | `valid_i/valid_o/ready_i/ready_o/handshake/stall/backpressure/full/empty` → **all zero**. Substring hits for "ready" are 3 prose words (`already` ×3: `scheduler.py`, `tiling.py`, `pipeline.py`); "reset" hits are `reset_stats` and a `"""does not reset"""` docstring. `valid_rows`/`valid_cols` are tile extents, correctly excluded. Repo-wide `def reset` exists only as cache/routing-table clears |
| `bits_needed` in `norn/digital/mac.py` is the authority and the brief's `docs/COMPONENT_CONTRACT.md` §5.5 citation is wrong | **CONFIRMED** | Read both files; brute-forced the formula | `mac.py:101 bits_needed(k, a, w) → a + w − 2 + ceil(log2 k) + 1`. `COMPONENT_CONTRACT.md` has **no §5.5** — §5 is "Energy contract" and names no width formula. Brute force over a,w ∈ 2..16 × 28 K values = **6300 cases: 0 undersized, 5118 exact, 1182 conservative by ≥1 bit** — a sufficient bound, never unsafe, sometimes loose (k=1,a=2,w=2 → 3 vs 2) |
| a 32-bit accumulator is required because `TileMap.run` accumulates full-K; a 20-bit register overflows on the second row-tile | **CONFIRMED** | Read `tiling.py`; computed the worst case | `tiling.py:493` `out[:, t.n0:c1] += res.values[:, : t.valid_cols]` with the docstring "Row-tiles … are *partial* sums along K, so they accumulate into the same output lanes". A 32-row pass worst case `32·127·127 = 516,128` < 2^19−1 = 524,287 (just inside 20 bits); two passes overflow. Full K=4864 INT8×INT8 → `bits_needed` = **28**; INT8×INT4 → **24**. 32 bits covers K ≤ 131,072 (151,936 needs 33) |
| the cycle model charges no bank-conflict penalty and at 128×128 load 256 vs compute 255 — one cycle | **CONFIRMED** | Read `scheduler.py:279-302` and recomputed | `compute = passes·(rows + cols + batch − 2)` = 128+128+1−2 = **255**; `load = ceil(rows·cols·weight_bits / sram_bits_per_cycle)` = ceil(131072/512) = **256**. No conflict term exists anywhere |
| the 31 tests test the claims or merely restate constants | **CONFIRMED substantive, with a stated limit** | Read all 41 tests | Genuinely independent: `test_protocol_vocabulary_is_genuinely_absent` re-greps the tree; `test_bits_needed_is_macs_formula_not_a_restatement` imports the real function; `test_test_counts_come_from_files_that_exist` re-counts AST. Weakness: the 13 block **statuses are judgement calls** inside `agent_e_readiness.py`; no test can falsify a verdict, only its shape. **The brief's "31 tests" is wrong: 41 shipped, `41 passed in 1.50s`** |

### Part 3 — Agent A's quantisation codec

| claim | verdict | method used | evidence |
|---|---|---|---|
| `bits_per_weight = 8·packed_bytes/n_weights` is honest | **CONFIRMED** | Recomputed over all 72 FFN tensors from the checkpoint | `C_uniform_g32` = **4.500251483200188**; `packed_bytes` = 176,514,696 = `n_weights × 4.5/8`; `n_weights` = 313,786,368 = `24·(4864·896·2 + 896·4864)` exactly |
| the theoretical overhead is 4 + 16/32 = 4.5 bits, and the 0.00025 is explainable | **CONFIRMED** | Split the payload into header bytes and code bits | `payload_bits_per_weight` is **exactly 4.5**; the excess 0.0002514832 = **9,864 header bytes** (137 B/tensor × 72 of `_frame` length + JSON header) plus tail padding. It is framing overhead, **not** quantisation |
| `F_mixed_block` has `int8_block_frac = 1.0`, so it is not mixed | **CONFIRMED** | Compared payloads tensor by tensor against `P_int8_g32` | `int8_block_frac = 1.0`; **0 of 72 tensors differ** (`F_mixed_vs_int8_bitwise_equal_everywhere: true`); 8.5316 b/w = 8 + 0.5 + 0.03125 → it is INT8 g32 plus a 1-bit flag that is dead weight. `F_mixed_int46` likewise (6.53 b/w = INT6 + flag) |
| round-trip is exact, including negatives/zeros/extremes/random | **CONFIRMED (and better than their own tests)** | Wrote my own reference packer/unpacker and decoders from the docstrings, not from the code; 15 formats × 8 adversarial tensors = 120 cases | **max reference-decode error = 0.0 across all 120**; 0 non-finite; two's-complement sign extension correct (`u ≥ 2^(b−1) → u − 2^b`). The extreme-value and zero-row fallbacks are correct. Caveat D11: 11 cases are not *idempotent* under re-encode, and `A_uniform_g128` never executed (8/8 "not divisible") |
| `tau_derivation` arithmetic: tau = 0.0326, `promotable_block_fraction_at_4p5 = 0.0` | **arithmetic CONFIRMED, claim REFUTED as meaningful** | Recomputed the closed form; then measured the real block distribution over 9.8 M blocks | The arithmetic is right (`c` = 11.736, `nrmse_for_1p05` = 0.06527, tau = 0.03264). But `promotable = max(0, (4.5 − 4.500251)/4) = 0` **only because the header overhead already exceeds the budget** — the constraint binds before any block is considered. Meanwhile tau = 0.0326 < **min block NRMSE 0.042856**, so it promotes **100%**. The two outputs of the same function describe two different formats (D09) |
| SQNR matches the frozen contract and is FFN-only | **definition CONFIRMED, edge cases REFUTED** | Read `phase4/CONTRACT.md:83-93`; executed the zero-input paths | Definition is `10·log10(Σy²/Σ(ŷ−y)²)` ✓, scope is **FFN only** ✓ (72 tensors, 313,786,368 weights, `sqnr_by_proj` gate/up/down). But `"undefined_0_0"` and `"-inf"` are **unimplemented** (D08): both-zero returns `"inf"`; zero-reference-with-error raises `math domain error` |

### Part 4 — cross-cutting

| check | verdict | method | evidence |
|---|---|---|---|
| hardcoded result masquerading as measurement | **CONFIRMED CLEAN in artifacts; ONE VIOLATION in prose** | Swept `provenance` in all `raw_data/phase5/*.json`; grepped reports for `measured` | Every artifact present at audit time carries a `provenance` field; the **20 distinct strings** are all SIMULATED / ESTIMATED / ASSUMED / REPOSITORY-DERIVED and **none** claims MEASURED (`"SIMULATED from ESTIMATED/ASSUMED constants; no measured energy"`, `"REPOSITORY-DERIVED arithmetic. No hardware was run."`). `ENERGY_AUDIT.md:241` is the exception (D04). Also `agent4_energy.py:1474-1506` hardcodes verdict strings (D14) |
| reuse of pre-computed logits / cached outputs | **CONFIRMED CLEAN** | Read the cache paths in `agent_a_quant.py` | The only cache is the **fp32 baseline**, keyed on a `window_fingerprint` over the actual token ids — a legitimate memoisation of an expensive forward pass, invalidated when the windows change. `QuantizedFFN` reuses its **own freshly encoded** payloads for the forward pass (same codec, same tensor), not a previous model's logits. No logit file exists anywhere in `raw_data/` |
| baselines differ between experiments | **CONFIRMED, correctly handled** | Compared `a2_baseline.json` (Phase 4 fp32) with `a_fp32_baseline.json` (Phase 5) window by window; checked `a2_digital.json` | Phase 4 ships **two** baselines — 5-window (17.024375276029822) and 20-window (19.319852919607456) — and **each ratio is divided by its own same-window baseline** (`digital_int8w_int8a` uses 17.0244 with `n_windows` 5; `digital_int8w` uses 19.3199 with `n_windows` 20). No cross-baseline ratio is formed. Phase 5 vs Phase 4 drift is 5.68e-05 max ΔNLL (D15), a uniform offset |
| tokenizer / dataset changes | **CONFIRMED CLEAN** | Hashed the corpus; checked window fingerprints | `sha256(wikitext2_test.txt) = 696cca6b65a171b0a358a4be6732cdfdf2dd6164a32e20fd70e3c13fc4dfae83`; window fingerprints recorded per row (`92e31556…` region1, `305255d6…` region2) |
| different model versions | **CONFIRMED CLEAN** | Listed checkpoints; checked config | One checkpoint on disk, `/home/meth/norn_chip/phase4/models/Qwen2.5-0.5B/model.safetensors` (942.3 MB, bf16 on disk → fp32 in memory). 494,032,768 params; FFN subset 313,786,368 verified by multiplication |
| different rounding schemes between variants | **CONFIRMED CLEAN except one documented divergence** | Read every codec's `_round_half_even` and the project's `saturate_int` | All codecs quantise with `np.rint` (round-half-to-even). One genuine divergence, self-flagged: `norn/digital/mac.py` clips to `±2^(b−1)` while `norn/core/fixedpoint.py:saturate_int` and `requant.py` clip to `±(2^(b−1)−1)` — the ADC's −128 costs one accumulator bit |
| simulation presented as physical measurement | **ONE VIOLATION** | See D04 | `ENERGY_AUDIT.md:241`. Everything else is labelled |
| units confusion (fJ/MAC vs pJ/MAC vs pJ/token vs W vs TOPS/W) | **CONFIRMED CLEAN in artifacts, ONE TRAP in prose** | Read `c_audit.json` A7 and the energy tables | Phase 4 quotes "17.8 fJ/MAC (analog only)" beside "32.9 mJ/token"; the analog share is **11.3 fJ/MAC** of a **4542.2 fJ/MAC** whole-token cost — the fJ/MAC figure is 0.15% of the token. A reader taking 17.8 fJ/MAC as the architecture's efficiency is off by **402×**. All figures are labelled; the trap is juxtaposition, not mislabelling |

### Coordinator self-audit S1–S10 and the accounting convention — claims under test

| item | verdict | method | evidence |
|---|---|---|---|
| **S1** double-counted 13.5 W converter bias, fixed | **CONFIRMED** | See claim 1 | `coord_energy_audit.json["static_split_uj"]`; the fix is in the shipped data, not just in a comment |
| **S2** min share 45 should be 43 | **CONFIRMED** | Exhaustive sweep | `d_sensitivity.json["share_quantisation"]["true_first_passing_share"] = 43` |
| **S3** "ADC FoM irrelevant" overstated | **CONFIRMED** | FoM sweep 5e-15…5e-11 | See claim 5 |
| **S4–S10** (field names, path bugs, 1 Gbit, Gate-2 latency, 512× row overstatement, unused arg) | **UNVERIFIED (not re-derived)** | These are claims about the coordinator's own earlier drafts; the scripts as they now stand run correctly | Marked UNVERIFIED rather than assumed — see §3 |
| **§4 accounting convention: own-duration 3.619× PASS / matched-throughput bias-gated 1.508× PASS by 0.5% / ungated 1.404× FAIL by 6.4%** | **CONFIRMED to 4 dp** | Re-derived all 8 rows with my own chain at `dram_bit_j = 20 pJ`, `own = dynamic + static`, `mt = dynamic + (leak·interval − conv·(interval − own_duration))`, `interval = max(dur_control, dur_hybrid)` | `d_dram.json` arithmetic: own 3.6188, matched 1.5081, harsh 1.4043. **But note where the PASS rows sit:** both need `hold_kv` + INT8 + R=128, and the 1.508 winner uses `dev=2`, which the coordinator's own note calls a 4-bit device. At the coherent dev=16: own 1.9752, matched 0.7548 → **FAIL** |

---

## 2b. Test ledger

`tests/phase5/test_audit_findings.py` — **35 tests, `35 passed in 0.62s`**, no
model load, no GPU. Every defect above is pinned by at least one test; each test
asserts the *measured* state, so a silent regression fails it and a deliberate
fix also fails it (re-adjudicate, do not delete).

| defect | pinning test(s) |
|---|---|
| D01 area laws, D01b periphery constants | `test_D01_two_area_laws_give_opposite_die_fit_verdicts`, `test_D01b_three_different_periphery_constants_in_one_project` |
| D02 INT8 device count | `test_D02_int8_headline_uses_a_device_count_its_own_note_calls_4bit`, `test_D02b_int8_advantage_reverses_at_a_coherent_device_count`, `test_D02c_device_count_degrades_both_precisions_not_only_int8` |
| D03 SRAM density | `test_D03_kv_onchip_headline_moves_015_when_sram_density_is_defensible` |
| D04 "measured" prose, D04b artifact provenance | `test_D04_energy_audit_calls_a_one_percent_energy_share_measured`, `test_D04b_no_artifact_claims_measured_energy` |
| D05 frontier rows / grid artefact / step function / latency caveat | `test_D05_frontier_table_rows_refuted_individually`, `test_D05b_frontier_artifact_minimum_is_a_grid_artefact`, `test_D05c_ratio_is_piecewise_constant_in_share_not_interpolable`, `test_D05d_frontier_latency_caveat_is_not_reproducible` |
| D06 DRAM constant and its direction | `test_D06_dram_bit_constant_is_four_times_low`, `test_D06b_correcting_dram_moves_the_ratio_down_not_up` |
| D07 packer endianness, D07b untested format | `test_D07_pack_fixed_16_and_32_bit_paths_are_little_endian`, `test_D07b_uniform_g128_was_never_round_trip_tested` |
| D08 SQNR sentinels | `test_D08_sqnr_contract_edge_cases_unimplemented` |
| D09 tau contradiction | `test_D09_tau_promotes_every_block_while_rate_says_zero_are_affordable` |
| D10 "mixed" is INT8, D10b header overhead | `test_D10_mixed_format_is_bit_identical_to_int8_group32`, `test_D10b_bits_per_weight_excess_over_theory_is_header_bytes_not_quantisation` |
| D11 idempotence | `test_D11_outlier_and_lloyd_formats_drift_under_reencode` |
| D12 test count, D13 dead code, D14 verdict literals, D15 baseline | `test_P4_report_test_count_is_a_subset_of_the_suite`, `test_P4_component_table_is_dead_code`, `test_P4_gate3_verdict_fields_are_string_literals_not_derivations`, `test_P4_single_fp32_baseline_per_window_set` |
| Part-2 CONFIRMED claims (regression guards, not defects) | `test_P2_bits_needed_is_a_sufficient_bound_never_undersized`, `test_P2_tilemap_accumulates_across_row_tiles`, `test_P2_cycle_model_one_cycle_margin_and_no_bank_conflict_term`, `test_P2_no_handshake_vocabulary_anywhere_in_the_digital_path`, `test_P2_absent_blocks_really_have_neither_model_nor_tests` |
| D16 artifact churn | none — a test cannot pin a file that is being rewritten |

---

## 3. What I could not verify, and why

| item | why | what it would take |
|---|---|---|
| **any** energy, power, or area figure as a physical fact | There is no power meter, no fabricated array, no PDK and no silicon. Every number here is arithmetic over ASSUMED constants (leakage density 0.05 W/mm², NVM read multiple 2.0, converter bias 50 µW/6-bit, FoM 50 fJ/step, cell 12F² at 20 nm) | A test chip plus a source-measure unit; an extracted RC deck from a real PDK |
| which area law is *correct* (D01) | Both are self-consistent; neither is validated against a published macro. agent4's 20 nm/12F² is documented as a modelling choice; memory_area's 28 nm 1T1R numbers are literature-plausible. **I can only show they disagree, not which is right** | A published ReRAM/mask-ROM macro area at a named node, or a memory compiler report |
| whether `analog_devices_per_weight` should be 2 or 16 for INT8 (D02) | The model treats it as a free parameter and the coordinator's note gives semantics; no electrical simulation of a 256-level cell exists in the repo | A device-level model of multi-level ReRAM retention/drift, or measured 4-bit/8-bit cell data |
| the full Phase-5 test suite passing (218 test functions) | `pytest tests/phase5/ -q` **stalled after 57 dots with no summary line and the process vanished** (agent_a_quant tests invoke real model forwards; 6 GiB RAM). I did **not** rerun the model-loading suites | A machine with more RAM; run `test_agent_a_quant.py` and `test_agent_c_energy.py` separately. **My own 35 tests pass (`35 passed in 0.62s`)** |
| S4–S10 in the coordinator's self-audit | They describe defects in scripts I was told are read-only, and the fixed versions are what I audited. Re-deriving the *history* would require the earlier drafts, which are not on disk | The coordinator's draft history |
| Gate-1 quality claims (INT4 PPL 1.226–1.522, INT8 1.002) | Requires model forwards; Agent A's PPL run was still in flight while I worked, and 6 GiB is not enough to run it concurrently | The `GPU_HANDOFF.md` machine |
| the exact provenance of the 5.2e-05 baseline drift (D15) | Two different load paths (bf16 on disk → fp32) and possibly different torch builds; no run log preserves the difference | Rerun both baselines on one interpreter with one loader |
| F_mixed_block's final shipped numbers | The artifact was rewritten under me **three times** during the audit (`a_formats.json` 14:49 → 16:17; `a_formats.jsonl` 0 B → 4,331 B → absent; `F_mixed_*` present → removed). My measurements are of the 15:50 version | A frozen artifact and a hash |

---

## 4. What would change my mind

**D01 (two area laws).** Show that `coord_memory_area.py` and `agent4_energy.py` are
answering *different* questions — e.g. that one is "the NVM array alone" and the
other "the whole die including logic", making the 1.76× a category difference
rather than a contradiction. They both take `(params, bits)` and both emit
`fits_one_die` against the same 858 mm², so as written they claim the same thing.

**D02 (INT8 at dev=2).** Show that `analog_devices_per_weight` is a *cell-count*
multiplier rather than a *resolution* multiplier — i.e. that eight devices per
weight are not needed for 8 bits. If `device_note["2"]` is wrong and dev=2 can
genuinely represent 256 levels, the +0.844 stands. Nothing in the model
distinguishes the two readings; only the note does.

**D04 ("measured").** Produce the Phase-2 or Phase-4 artifact that reports the
analog datapath at ~1% of full-system energy. I grepped every `*.md` in
`phase4/reports/phase4/` and found `<1%` claims only for *the crossbar alone*
(`04_GATE3_FULL_SYSTEM_ENERGY.md:525,750`). A file that states the 1% figure with
a provenance would move this from CRITICAL to a citation.

**D03 (SRAM density).** Show a 28 nm SRAM macro at ~1 mm²/MB. That is 0.125 µm²
per bit, i.e. **26× worse than a 6T bitcell's 0.0047 µm²**. Even a deliberately
pessimistic embedded SRAM with large periphery is 0.05–0.1 mm²/MB. If a real
macro at 1.0 exists, the 2.197 headline is safe.

**D05 (frontier rows).** Show that the ratios are *supposed* to be read as
"smallest point on a coarse design grid", not "the minimum required R". The
table's own words are "R ≥ 15", "R ≥ 45", "R ≥ 256" — inequalities, so the
minimum reading is the natural one. Note also that 1.25× and 1.5× were wrong
*pessimistically*, which no sampling argument explains.

**D06 (DRAM constant).** Show that 5 pJ/bit is intentional for this architecture
(e.g. a hypothetical on-package DRAM at 5 pJ/bit) and `norn/core/energy.py`'s
20 pJ/bit is the stale one. Both cannot be right; the library comment says
"20 pJ/bit" and cites Horowitz.

**D09 (tau).** Produce a tau that both keeps the 1.05× quality target and lands
under 4.5 b/w. My sweep over 9.8 M real blocks says the smallest b/w reachable
while promoting a non-trivial fraction is ~6.2 b/w at tau = 0.10 (which admits
43% of blocks and an unmeasured quality loss). If a 4.5 b/w mixed format exists,
it is not this one.

**"Mixed" (D10).** Show a block that stayed at INT4. There are none: 0 of 72
tensors differ from plain INT8.

---

## 5. Bottom line

The **arithmetic** of Phase 4 and Phase 5 survives an adversarial
re-implementation: five headline ratios reproduced to four decimals by a chain
sharing no code, component by component to 0.000e+00. That is real corroboration
and it should be kept.

The **conclusions** do not all survive:

1. **The INT8 result reverses** when the device count is made coherent with the
   model's own note (2.227 → 1.261, worse than INT4, and does not fit). The
   sentence "this is the strongest single piece of evidence for the architecture
   in the whole project" is unsupported by the model it cites.
2. **The die-fit question has two answers** from two of the coordinator's own
   scripts, differing by 1.76×, and the report's conditional pass depends on
   which one you read.
3. **The KV-on-chip number is 15% inflated** by an SRAM density 26× too
   pessimistic; the honest range is 1.91–2.20, not 2.197.
4. **Every §6 design threshold is wrong**, and for 2.0× it is wrong in the
   direction that matters: the stated operating point (R=256 at 50 µW) reaches
   only 1.979×.
5. **The Gate-3 constant is 4× optimistic**: correcting `dram_bit_j` moves the
   7B ratio from 1.383 to 1.193.
6. **A 1% energy share is called "measured"** in a project with no measurement,
   and the figure is not in any Phase-2/4 report.

The single most important structural finding is still the coordinator's own:
**Gate 3 has no single answer** — 3.619× / 1.508× / 1.404× from identical
components, depending on an accounting convention the frozen contract never
fixed. I reproduced those three numbers exactly. But the 1.508× "PASS by 0.5%"
also depends on a device count the model's own note calls 4-bit, so even the
conditional pass is doubly conditional.

No number in this document is a measurement.

---

## 6. Coordinator's adjudication (added after the audit was delivered)

Every CRITICAL and HIGH finding is accepted. Two were fixed in code, one was
found to have a *different* root cause than reported, and one was overstated by
the auditor.

### D01 — ACCEPTED, and the auditor's framing was incomplete

D01 is correct that two scripts gave opposite die-fit verdicts. The root cause is
narrower and more embarrassing than "two area laws": **the word "periphery
multiple" meant three different algebraic things.**

| file | expression | what "2.0" meant |
|---|---|---|
| `phase4/scripts/agent4_energy.py:706` | `n * 12 * (20e-9)**2 * 1e6 * 2.0` | total = array × 2.0 |
| `norn/core/architecture.py:166` | `peripheral_overhead: float = 6.0` | total = array × 6.0 |
| `coordinator_memory_area.py` (before) | `arr * (1.0 + p)`, p ∈ 1.8–2.6 | total = array × **2.8–3.6** |

So the same nominal 1.6 described 1.6× in one file and 2.6× in another, and that
alone is the 517.5 vs 912.9 mm² gap.

**Which was right?** Neither convention, as stated; but the memory report's
*verdict* was wrong. Its additive multiple produced a storage-macro area that
already contained the data converters, while the energy model charges converters
separately as `converter_area_mm2` — a bank that is 97% of the die at 1:1
sharing. Double-counting them is what made writable ReRAM look like it missed
one die.

Fixed in `scripts/phase5/coordinator_memory_area.py`: `PERIPHERY` is now
`{"mask_rom": (1.2, 1.6), "reram": (1.5, 2.2)}` and `total = arr * p` with p a
direct multiple. Physical justification: 20–60% overhead is normal for a memory
macro with decoders and sense amps; 160–260% describes a macro that already has
its converters.

**Corrected 7B INT8 result:** mask ROM 4F² 0.29 dies; 6F² 0.43; **ReRAM 1T1R 6F²
0.64 (fits)**; ReRAM 10F² 1.06 (does not fit, by 6%). The claim in
`MEMORY_AREA_REPORT.md` that *writable* memory costs the single-die property is
**withdrawn** — the mask-ROM decision must rest on read energy and the absence of
a write path, not on area. New tests: `tests/phase5/test_area_law.py` (10, pinning
all three legacy laws so a fix that cannot reproduce them cannot claim to have
understood them) plus a rewritten `test_total_area_is_array_times_a_total_multiple`
that also asserts the two conventions are distinguishable.

### D02 — ACCEPTED, and it is the most consequential finding in the phase

The `dev=2` / `dev=16` incoherence stands. `analog_devices_per_weight=2` is one
differential pair per logical weight, which supports ~16 levels — a 4-bit
quantity — so using it for the INT8 arm assumes a 256-level analog cell that
nothing in the project demonstrates. At `dev=16` (eight differential pairs =
bit-sliced INT8) the ratio is 1.2607 and the area is 1,162–1,399 mm², i.e. 1.4–1.6
dies.

Accepted consequence: **there is no configuration in which a coherent device
count passes Gate 3 and fits one reticle at 7B.** `ENERGY_AUDIT.md` has been
re-headlined to say "CONDITIONAL PASS at 7B **only at 2 cells/weight**" and the
"strongest single piece of evidence" framing is replaced by "the headline number
is the weakest configuration's number".

### D03 — ACCEPTED with the auditor's own magnitude

`sram_mm2_per_mb = 1.0` is 26× pessimistic against a 28 nm 6T bitcell. The
honest KV-on-chip range is **1.91–2.20×**, not 2.197. Direction survives.

### D04 — ACCEPTED; the "measured" wording is gone

`ENERGY_AUDIT.md` no longer calls the ~1% datapath share measured. It reads
SIMULATED, with the provenance of every contributing parameter named. The
auditor is also right that the premise test cannot catch this class of error
because it only scans `*.py`; a prose scan of `reports/` for the literal
"measured" is now a standing check before any report is signed off.

### D05 — ACCEPTED, and this was the worst of my own errors

The §6 ladder quoted `R≥15`, `R≥27`, `R≥45`, `R≥256` from a **linear
interpolation between sampled grid points**. None of those described an
evaluated design. Replaced by `scripts/phase5/coordinator_share_ladder.py`, an
integer bisection that evaluates every point it reports, run for both
KV-placement scenarios:

| target | spill (`auto`) | holds one die? | KV resident (`sram`) | holds one die? |
|---|---|---|---|---|
| 1.0× | R=16 (1.029) | 718 mm² yes | R=7 (1.017) | 1,696 mm² no |
| 1.25× | R=26 (1.273) | 515 mm² yes | R=10 (1.277) | 1,324 mm² no |
| 1.5× | **R=43 (1.513)** | 380 mm² yes | R=14 (1.547) | 1,071 mm² no |
| 2.0× | R=512 (2.042) | 194 mm² yes | R=26 (2.034) | 784 mm² yes |

The inversion is the whole design tension: **spilling the KV cache is what makes
the design fit; holding it is what makes the ratio pass.** At 100–200 µW converter
bias, 2.0× is unreachable at any share (best 1.979 / 1.864), which is also
D05's point. The auditor's "2.0× → 512 at 50 µW, 64 at 10 µW" is reproduced.

### D06 — ACCEPTED, already recorded

`dram_bit_j = 5 pJ` in `phase4/scripts/agent4_energy.py:307` against
`norn/core/energy.py:124` = 20 pJ. Correcting both arms moves 1.383 → 1.1934.
`tests/phase5/test_energy_reconciliation.py` pins the project constant and
records Phase 4's so nobody can "fix" the table instead.

### D06b — the auditor's own error, refuted

The audit states that correcting `dram_bit_j` to 20 pJ moves the ratio *up* to
**2.3622**. That is arithmetically impossible: 7.7731e-2 ÷ 2.3622 = 3.291e-2 J,
which is the hybrid's *unchanged* 5 pJ total — the 4× was applied to the control
arm only. `kv_read_j` is identical in all three architectures (10.7374 mJ at
5 pJ, 42.9490 mJ at 20 pJ, `kv_read_identical_across_arms: true`), so a correct
constant change adds the same 32.2 mJ to both arms and the ratio moves *down*.
The standing lesson: **a correction to a term both arms pay cannot swing the
ratio in the direction of its own magnitude; if it does, one arm was not
corrected.**

### D07–D09 — accepted, tracked

D09 (the degenerate `tau`) is the sharpest of the three and is now a reported
finding rather than a footnote: `derive_tau` emits 0.0326, below the minimum
block NRMSE of 0.042856, which promotes 100% of 9.8 M blocks while its own rate
rule says 0% are affordable. The mixed-format family is therefore reported as
**degenerate** throughout `QUANTIZATION_REPORT.md` and excluded from every
conclusion.

### D10–D16 — recorded, not disputed

D12 is correct that "100 tests" was a five-file subset of 218; the final test
count in this phase is reported as the sum of named suites, not an
undifferentiated number.

### What the audit changed in the project's verdicts

Three claims were withdrawn outright: that writable memory costs the single-die
property (D01), that INT8 is the strongest evidence for the architecture (D02),
and that the design thresholds in §6 were evaluated designs (D05). Two were
narrowed: the Gate-3 conditional pass (D02, now doubly conditional) and the
KV-on-chip ratio (D03, 1.91–2.20). One wording defect was removed (D04).

What survives every challenge is the energy chain's arithmetic and the structural
finding that Gate 3 is a context-length gate in disguise.
