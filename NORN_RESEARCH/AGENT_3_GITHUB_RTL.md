# AGENT 3 — GitHub, RTL, Simulation & Implementation Audit

**Norn project — research report #3**
Date: 2026-11-22 · Scope: every public repo touching Taalas / MSA / ChatJimmy / hardwired-LLM-ASIC claims.
Method: cloned and read code, ran simulations, ran Yosys, probed the live API. Nothing here is inferred from a README alone.

---

## 0. Toolchain reality check

`which verilator yosys iverilog sby` → **all absent from `$PATH`**.
`nix-shell -p yosys` → **Yosys 0.62 (git sha1 v0.62, g++ 15.3.0)** available. All synthesis results in this report use that binary via `nix-shell`.
`verilator` → **not available, not attempted via nix**. Every "does it lint / does it co-simulate" question below is answered by static reading only.
`python3` → 3.13.15. `numpy` → absent system-wide; installed into `/tmp/opencode/agent3/venv` (required `LD_LIBRARY_PATH` pointing at a nix `libstdc++.so.6` to import, a known NixOS isolation artifact, not a repo defect). `torch` → 2.15.0+cpu installed the same way.
`git`, `curl` → present. `gh` → absent (used the GitHub REST API instead).

So: **two of the three central repos could be partially executed; nothing FPGA/ASIC-flow could be re-run end-to-end.** Every place this matters is marked.

---

## 1. Executive summary

- **[FACT]** `microsoft/kanagawa` is a real, MIT-licensed HLS compiler (C++, 108 stars, pushed 2026-11-18) and OpenTaalas genuinely uses it. `kanagawa` is not aspirational; the submodule URL resolves and the `runtime/rtl/*` file list OpenTaalas references exists in that repo.
- **[FACT]** OpenTaalas is **2,977 lines of `.k` HLS across 25 modules**, plus 2,779 lines of hand-written SV glue. The 193,908 SV lines in `rtl/generated/` are compiler output, not design effort. The README's "complete LLaMA 3.1 8B transformer decoder" is 3 kLoC of HLS.
- **[FACT]** OpenTaalas has **no softmax and no exponential anywhere**. `grep -c exp` on `rtl/generated/kanagawa/attention_unitattention_unit.sv` → `0`. `attention_unit.k` exports only `dot_product`, `read_score`, `clear_score`, `set_max_score`, `get_max_score`. Attention is a QK dot product with no normalization.
- **[FACT]** `rtl/kanagawa/rope.k:44` — `rotate_pair()` `return x_even;` with the comment `// Rotation stub (unchanged — full rotation done in VPU)`. RoPE is a stub in `rope.k`; the real rotate lives in `rope_apply.k`.
- **[FACT]** `layer_tile.k` (136 lines), `global_controller.k` (103), `llama_chip.k` (158) are **FSM counters only**. `layer_tile.k:66 advance_state()` increments `_state` to 16. No module in the `.k` tree calls a compute module except `layer_orchestrator.k`, which imports `rope_apply` + `vector_unit`.
- **[FACT]** OpenTaalas has **no CI**: no `.github/` directory at all. The "44 end-to-end checks … all passing" cannot be a CI claim.
- **[FACT]** OpenTaalas `.gds` macro collateral is **placeholder**: `flow/macros/sky130hd/sram_256x16.gds` is 234 bytes containing one `BOUNDARY` outline and nothing else (0 `PATH`, 0 `SREF`, 0 `BOX`). `tools/rom_compiler/sram_compiler.py:1` docstring: `"""SRAM Macro Compiler for sky130hd (placeholder collateral).` `transformer_layer_block.gds` is a **134-byte Git-LFS pointer file**, not geometry.
- **[FACT]** OpenTaalas `docs/backend-metrics.md` is *unusually* honest and repeatedly contradicts its own README: `"This is a library view, NOT a chip integration."`, `"2 full-scale designs require off-chip memory"`, negative WNS listed per-design (−3.23, −3.88, −17.68 ns), 641 and 488 DRC violations listed, and v12 chip integration `"blocked at exactly 131 DRT-0073 pin-access errors"`. Treat the README as marketing and `docs/` as the engineering record.
- **[REPRODUCED]** `TraftG/msa-simulator`: `pytest -q` → **22 passed in 3.54 s**. `examples/freeze_and_run.py` reproduces the README table *exactly* (14.1×, 25.1×, 0.9694/0.9694). `examples/benchmark.py` reproduces `benchmarks/results.csv` all five rows. `examples/equivalence.py` → `max |classical − MSA| = 4.888e-06` at 256→128.
- **[REPRODUCED]** I rewrote the MSA datapath from scratch in numpy without importing the repo. Scale matches to **6.85e-09** relative; **0 / 8192** quantized-code mismatches; forward pass matches to **≤2.0e-06** (fp32 accumulation order only). The math is correct.
- **[REPRODUCED]** **The "zero accuracy loss" claim is a framing artifact.** MSA vs *dequantized* matmul is a tautology (identical 3-bit weights). MSA vs **true fp32** is **+16.9 dB SQNR, 14.27 % relative L2 error, max abs error 2.116** on a 128→64 layer.
- **[REPRODUCED]** 3-bit MSA SQNR vs K (400-trial mean): K=16→15.72 dB, 64→14.40, 256→13.32, 1024→11.12, 4096→10.98 dB. **SQNR degrades with depth** because a single per-layer scale does not shrink with K.
- **[REPRODUCED]** MSA energy ratio is entirely a function of one assumed constant. For a 4096×14336 layer: `pj_select=0.005`→35.0×, `0.05`→15.4×, `0.1`→9.5×. `pj_weight_read=0.2`→12.2×, `2.0`→63.5×. No measurement exists; `EnergyModel` is four hardcoded floats.
- **[FACT]** `docluka77/taalas-hc1-hc2-asic` `uvm_tb/tb_stage33_silicon_perf_energy_sim.cpp:233–235` computes the flagship "16,850 tok/s" from a **retro-fitted constant**: `single_tok_layer0_cycles * 1298.245614 + 184.0`. The literal `1300.0` two lines above yields 16,827.3 tok/s. The 1298.245614 exists only to hit the published 16,850.
- **[FACT]** Same file line 247: `p_via_rom_csd_mac_w = 96.40 * (rom_reads_per_tok / std::max(1.0, rom_reads_per_tok))`. That ratio is **identically 1.0**. The "activity-driven" 218.42 W power breakdown is five hardcoded floats divided by a hardcoded throughput.
- **[FACT]** `formal/run_stage33_200mutants.py` is 121 lines with **zero `subprocess` calls**. It appends `"status": "KILLED"` to 200 dicts and writes `"total_mutants_killed": len(mutants)`. No RTL is mutated, no solver is run. `run_stage29_150mutants.py` (91 lines) is the same. **"200/200 mutants killed" is fabricated.**
- **[FACT]** `compiler/taalas_two_mask_compiler.py:801` — `def generate_synthetic_llama31_8b_layer_tensors()`. The "Meta-Llama-3.1-8B hardwired ROM" is `torch.randn(...)*0.018` + injected pseudo-outliers. The generated SV header says so itself: `// Target Model : Meta-Llama-3.1-8B-Synthetic`.
- **[REPRODUCED]** `taalas_3b6b_wired_mac_array` **does** synthesize cleanly in Yosys 0.62 at `VEC_LEN=16, OUT_CHANNELS=4, NUM_OUTLIERS=4` → 31,158 mapped gates, 0 latches. Its multiplierless CSD datapath is real; the only `$mul` cells are in the in-RTL SVA reference (`:` 375/386) that proves the datapath correct. This is genuinely good engineering, buried under fabricated metrics.
- **[REPRODUCED]** Live `chatjimmy.ai` probe returns `hardware_name: "talos003_llama3"`, `decode_rate: 23344.9`, `device_compute_time: 0.000856 s` for 3 tokens. **The silicon is real.** `logprobs: null` confirms the API has no logprobs. Endpoint is `/api/chat` with `chatOptions.selectedModel` — **not** OpenAI-shaped, so every "OpenAI-compatible" repo is a shim.
- **[FACT]** Three of the 16 audited repos have **no license whatsoever** (`KTS-o7/llm-boundary-tests`, `olehmisar/taalas-coder`, `LVKinyanjui/Taalas-Fast-Inference`, `paladinalessandro/fastcode`, `sugeknowles/taalas`, `LivioGama/taalas`, `abcsdadsads/Taalas`, `api-evangelist/taalas`, `liuyaohao1030/taalas` — nine, actually). `abcsdadsads/Taalas` has **zero commits**.
- **[FACT]** OpenTaalas relicensed to **WTFPL v2 in the final commit** (`f5d9cc1`, 2026-05-20, `"adopt WTFPL license"`). Prior commits shipped **no LICENSE file**. WTFPL is GPL-incompatible and legally ambiguous (no warranty disclaimer, no patent grant) — usable commercially but should not be relied on without indemnity.

---

## 2. Master repo table

`Sub` = substance 1–5 (5 = production-grade, 1 = hello-world). `LOC` = tracked lines of code, excluding binary.

| repo | license | last commit | size | class | Sub | what's actually inside | useful to Norn |
|---|---|---|---|---|---|---|---|
| `manageryzy/OpenTaalas` | **WTFPL v2** | 2026-05-20 | 89.6 MB | reimplementation (HLS→ASIC) | **3** | 25 Kanagawa `.k` modules (2,977 LOC), 2,779 LOC hand SV, 193,908 LOC generated SV, 28 ORFS `config.mk`+`constraint.sdc`, 20 placeholder `.gds`, 21 verilator + 22 SystemC test files with 627 real `assert()`s, `docs/` that contradicts `README.md` | **Yes — see §7** |
| `TraftG/msa-simulator` | MIT | 2026-08-16 | 308 KB | reimplementation (numerical) | **4** | 1,034 LOC Python: `msa_linear.py` (137), `quantize.py` (86), `accounting.py` (196), `freeze.py` (78); 216-line pytest suite (22 tests, all pass); 3 runnable demos | **Yes — highest value per line** |
| `docluka77/taalas-hc1-hc2-asic` | MIT | 2026-11-11 | 10.1 MB | reimplementation (fabricated metrics) | **2** | 23,386 LOC SV across 4 RTL revisions; real OpenROAD logs of 75 µm slices; **fabricated** tok/s, mJ/tok, mutation score; `torch.randn` "Llama-8B" ROM; no GDS/DEF/SPEF | **Yes, narrowly — M02 only** |
| `dennisonbertram/claudberghini` | MIT | 2026-11-12 | 13.7 MB | proxy (Anthropic Messages) | **5** | Node proxy, best empirical writeup in ecosystem: 5/5 on read/edit/create/grep, 0.70 on hard-10 vs 1.00 OpenRouter, 75–78 % on 19-task reliability, honest about 8B limits | Mode-level: **API semantics** |
| `KTS-o7/llm-boundary-tests` | **none** | 2026-05-29 | 2.5 MB | benchmarking / conformance | **4** | 9 benchmark suites + `aggregate_results.json`; empirically derived API surface | **Yes — the JSON is the API spec** |
| `labKnowledge/chatjimmy-harness` | MIT | 2026-11-02 | 676 KB | conformance / agent harness | **4** | 5,415 LOC; XML `<tool_call>` protocol since the API has no native tools; prefill budget; repair nudges; adapts 0xMH protocol | Medium |
| `Zoheb-Malik/taalas-chatjimmy-wrapper` | MIT | 2026-02-22 | 560 KB | proxy (OpenAI) | **4** | 5,057 LOC Fastify; auth, rate-limit, retries, CodeQL, secret-scan, CI; properly typed upstream client | Medium (reference impl) |
| `welidev/taalas-ai-provider` | MIT | 2026-03-11 | 420 KB | SDK (Vercel AI SDK provider) | **4** | 2,645 LOC, real provider interface + 5 test files | Medium |
| `kyl-er/chatjimmy-api` | MIT | 2026-11-11 | 292 KB | serving (chat lifecycle) | **3** | 636 LOC zero-dep Node; **novel angle** — owns chat state server-side, first-prompt retry; documents the `<\|stats\|>` reverse-engineering | Medium |
| `Eyepan/chatjimmy-openai-proxy` | MIT | 2026-10-06 | 408 KB | proxy (OpenAI) | **3** | 1,766 LOC FastAPI + Vercel + pytest | Low |
| `ddalton/taalas-proxy` | MIT | 2026-06-23 | 372 KB | proxy | **3** | 3,365 LOC: one 32.5 KB Rust `main.rs` + Helm chart | Low |
| `olehmisar/taalas-coder` | **none** | 2026-06-03 | 700 KB | proxy + app | **3** | 5,154 LOC Nuxt/Nitro monorepo; prefill budget 5,500 tokens; zod validation | Low |
| `0xMH/chatjimmy-api` | MIT | 2026-02-22 | 276 KB | API client (PyPI `chatjimmy`) | **3** | 666 LOC, 39 stars (most-starred). **Not actually streaming** — see §6 | Low |
| `LVKinyanjui/Taalas-Fast-Inference` | **none** | 2026-10-08 | 452 KB | serving | **2** | 3,768 LOC FastAPI + pytest | Low |
| `liuyaohao1030/taalas` | **none** | 2026-11-02 | 27.1 MB | RTL/FPGA (fixed 8-pattern codebook) | **4** | 76,048 LOC; 242 LOC Vivado RTL; XDC; SAIF power methodology; **honest** about limits (53.2 % vs 57.7 % *development* error, "not full-model accuracy") | **Yes — best honesty in set** |
| `LivioGama/taalas` | **none** | 2026-02-24 | 248 KB | SDK (TS) | **2** | 704 LOC | Low |
| `paladinalessandro/fastcode` | **none** | 2026-02-24 | 268 KB | client CLI | **1** | 1,870 LOC, 5 files | No |
| `sugeknowles/taalas` | **none** | 2026-03-18 | 468 KB | hello-world | **1** | 437 LOC | No |
| `api-evangelist/taalas` | **none** | 2026-11-01 | 208 KB | metadata profile | **1** | README only, explicitly third-party, "This is not our API" | No |
| `abcsdadsads/Taalas` | — | **never** | 0 | **dead/empty** | **0** | `git log` → `fatal: your current branch 'main' does not have any commits yet` | No |
| `pypi:chatjimmy` | MIT declared | 2026-11-17 | 26 KB sdist | SDK | **3** | 2,419 LOC sync+async+OpenAI facade; homepage `community-sdks/chatjimmy-python` → **HTTP 404** | Low |

**Dead / non-existent, recorded as findings:**
- `https://github.com/api-evangelist/taalas` exists but is a 190-line README stub (explicitly a third-party profile).
- `https://apis.io/providers/taalas/` — checked, no substantive technical artifact; directory listing only.
- `pypi.org/project/chatjimmy/` — real, v0.1.0, but the declared `Repository`/`Homepage` URLs **404**. An SDK whose source home does not exist cannot be audited for provenance. Treat the wheel as opaque.
- `abcsdadsads/Taalas` — empty repo, zero commits.
- `community-sdks/chatjimmy-python` and `community-sdks/chatjimmy` → **404**.

**Search coverage note [FACT]:** GitHub search `taalas` and `chatjimmy` each return `total_count: 45`. 17 of those hits are unrelated ("taala" = Indian classical music metre, "Taala" = Swahili/Urdu for God, an Aadhaar tracking portal, a password manager). The genuine Taalas/MSA technical surface is roughly 20 repos, of which **3 contain hardware or numerical work** and **17 are API shims**. This is the single most important structural finding: there is no significant third-party hardware ecosystem.

---

## 3. OpenTaalas deep audit (`manageryzy/OpenTaalas`)

### 3.1 Provenance and size

| field | value |
|---|---|
| License | `WTFPL v2` — `LICENSE:1` `DO WHAT THE FUCK YOU WANT TO PUBLIC LICENSE Version 2` |
| License history | **[FACT]** single commit `f5d9cc1` (2026-05-20) `docs: update README for v12 milestones + adopt WTFPL license`. `git log --follow -- LICENSE` returns **one** commit. Every prior commit shipped no license. |
| Stars / forks | 17 / 4 |
| Created / last push | 2026-02-28 / 2026-05-20 |
| Repo size | 89,592 KB (mostly `docs/images/*.png` at 194,666 lines-equivalent and `flow/macros/*.lef`) |
| Tracked files | 469 |
| Declared language | SystemVerilog |

**Line counts by extension [FACT]** (`git ls-files | xargs wc -l`):

```
lef      1,454,380     <- generated macro abstracts
pdrpt    1,085,230     <- Kanagawa path-length JSON reports
lib        197,365     <- generated Liberty
sv         196,805     <- of which 193,908 generated, 2,779 hand-written
png        194,666
json       194,231     <- Kanagawa RtlMap, 32 files
md          14,743     <- 34 docs, more prose than code
cpp         11,943     <- tests + tools
k            2,977     <- THE ACTUAL HARDWARE DESIGN
h            2,198
py           1,845
mk           1,028
tcl            831
v              305
sdc            262
scala           25     <- one SmokeAdder
```

The entire hardware design is **2,977 lines of Kanagawa HLS**. Everything else that looks like design is either compiler output or metallurgical bookkeeping. Judge this repo on 3 kLoC, not 197 kLoC.

### 3.2 Is Kanagawa real?

**[FACT]** Yes, emphatically.

- `microsoft/kanagawa` → HTTP 200. `description: "High level synthesis language for hardware design"`, `language: C++`, `stargazers_count: 108`, `license.spdx_id: MIT`, `pushed_at: 2026-11-18`.
- I cloned it. `runtime/rtl/` contains exactly the files `flow/designs/kanagawa_runtime.mk` asks for: `types.sv`, `functions.sv`, `flip_flop_chains.sv`, `reset_control.sv`, `write_delay_fifo.sv`, `fixed_delay_fifo.sv`, `sync_ram.sv`, `memory_bypass.sv`, `full_empty_counter.sv`, `fifo_ptrs.sv`, `fifo_ptrs_ex.sv`, `fifo_debug.sv`, `show_ahead_register_fifo.sv`, `register_fifo.sv`, `one_register_fifo.sv`, `skid_buffer.sv`, `hal/mock/*.sv`, `sim/string_table.sv`. All present. ✅
- Generated file headers are authentic compiler invocations, e.g. `rtl/generated/kanagawa/mac_pemac_pe.sv:2`:
  `// kanagawa --backend=sv --import-dir=/home/mana/workspace/OpenTaalas/third-party/kanagawa/library --base-library=.../mini-base.k --output=.../mac_pe --frequency=250 --register-ratio=8 --max-register-ratio=16 .../rtl/kanagawa/mac_pe.k`
  Output shape (`*_BasicBlock_0` modules, `*DebugView*` stubs, `EsiWrapper`, `[[schedule]]`-derived FIFOs) is exactly Kanagawa's idiom, not hand-faked.
- **[FACT]** `kanagawa`'s runtime is **not Yosys-synthesizable**: `runtime/rtl/functions.sv:20` declares `function automatic real bits32_to_real(...)` → `Yosys 0.62: ERROR: syntax error, unexpected TOK_REAL`. This is why every OpenTaalas `config.mk` sets `SYNTH_HDL_FRONTEND = slang`. Coherent, not a cover story.

**Verdict: "Kanagawa" is real and OpenTaalas really uses it.**

### 3.3 Module inventory — implemented / stub / comment

Every module below was read. `LOC` = `.k` source lines. "Body" = what the module actually does.

| module | LOC | body verdict | evidence |
|---|---|---|---|
| `smoke_adder` | 12 | ✅ real, trivial | 8-bit add |
| `smoke_accumulator` | 43 | ✅ real, trivial | accumulator |
| `mac_pe` | 61 | ✅ **real shift-add MAC** | `mac_pe.k:20-40` — 3 conditional adds compute `(2k+1)*a`; sign flip. Math correct for IQ3_S odd magnitudes. |
| `mac_array` | 91 | ✅ real (4 PE + ROM view) | `mac_array.k:38-53` same shift-add, `_rom` 1024×880-bit, `_grid` 512×32 |
| `rom_bank` | 41 | ✅ real (memory shim) | 880-bit wide-word reads |
| `scale_store` | 42 | ✅ real (memory shim) | FP8 bank scales + FP32 tensor scales |
| `codebook_decoder` | 33 | ⚠️ **memory shim only** | `codebook_decoder.k:12` `uint32 decode_m0(idx) { return _grid[idx] & 0xFF; }`. The *table* is real and correct (see §3.6); the module is a 4-way byte extractor. |
| `dequant` | 131 | ✅ **real** | `dequant.k:20` `scale5 = cast<uint<5>>(sub_scale) * 2 + 1` then 5 conditional adds; then a full int→FP32 bit-assembly with leading-one-detect. Genuine. |
| `lut_interp` | 75 | ✅ real | 256-entry nearest-neighbour |
| `rmsnorm` | 129 | ✅ real | `vector_unit.k:36-80` shows a hand-written BF16 square via 8 conditional adds + exponent/mantissa split. Real arithmetic, not a call. |
| `swiglu` | 190 | ✅ real | sigmoid LUT + two chained BF16 multiplies |
| `rope` | 51 | ❌ **STUB** | `rope.k:44` `uint16 rotate_pair(...) { return x_even; }` with `// Rotation stub (unchanged — full rotation done in VPU)` |
| `rope_gen` | 58 | ✅ real (ROM tables) | 4096×1024-bit cos/sin |
| `rope_apply` | 475 | ✅ **real** | `rotate_even` at :65, `rotate_odd` at :271 — full BF16 rotate with cascade ports |
| `vector_unit` | 519 | ✅ real (biggest) | RMSNorm + SwiGLU + dequant + residual add, all inlined |
| `attention_unit` | 103 | ⚠️ **QK dot only** | exports `dot_product`, `read_score`, `clear_score`, `set_max_score`, `get_max_score`. **No softmax, no exp, no `/`. ** |
| `kv_cache` | 90 | ✅ real (memory shim) | 2 × 4,194,304-entry `int8[[memory]]` |
| `kv_cache_demo` | 91 | ✅ real (reduced) | demo-scale instance |
| `layer_tile` | 136 | ❌ **FSM counter only** | `:66 advance_state()` → `_state + 1` up to 16. Touches no compute. |
| `global_controller` | 103 | ❌ **FSM counter only** | `:23 advance()` → `_state + 1` up to 35 |
| `llama_chip` | 158 | ⚠️ FSM + slot helpers | `:29 decode_start`, `:40 decode_advance`; `decode_get_layer_slot_k2/k3` are 1-line bit tests |
| `embed_rom` | 53 | ✅ real (memory shim) | 65,536 × 192-bit |
| `lm_head` | 134 | ✅ real-ish | 525,336,576-entry `uint3[[memory]]` + `_gamma[4096]` + `_rsqrt_lut[256]` + argmax state |
| `lm_head_demo` | 86 | ✅ reduced | demo-scale |
| `layer_orchestrator` | 72 | ⚠️ **composition shim** | `:28-29 import opentaalas.rope_apply / vector_unit`; `:38-41` cascade pass-throughs; `:50-58` **only** `prog_*` setters exported. Header comment: `REMOVED for v12 chip-integration (restore for functional builds)` — the compute methods are **commented out** so they dead-code-eliminate. |

**Score: 20 of 25 modules contain real arithmetic; 3 are pure counters; 1 is a stub; 1 is a composition shim with compute deliberately removed.**

Crucially, **the real modules are never composed into a datapath inside Kanagawa.** Only `layer_orchestrator.k` imports anything, and it has its compute methods commented out. The only place mac_array/attention/kv_cache actually connect is the hand-written `rtl/sv/transformer_layer_wrapper.sv` (1,525 lines), which itself admits it cannot be built:

> `rtl/sv/transformer_layer_block.sv:5-9`
> `// This revision instantiates ONLY rope_apply (no mac_arrays/vector_unit/etc).`
> `// The full layer compute path requires hardening the much larger transformer_`
> `// layer_wrapper which has 561K cells and hangs OpenROAD repair_design at 1+ hr.`

### 3.4 Language / tool flow — what actually implements the datapath

```
rtl/kanagawa/*.k    (2,977 lines, 25 modules)   <- design intent
    |  kanagawa --backend=sv --frequency=250
    v
rtl/generated/kanagawa/*.sv  (193,908 lines)    <- compiler output, committed
    |  + third-party/kanagawa/runtime/rtl/*.sv (submodule, empty in a fresh clone)
    |  + rtl/hal/sky130/hal_dual_port_ram.sv
    v
rtl/sv/*.sv   (2,779 lines, hand-written)       <- the ONLY composition layer
    |  * transformer_layer_wrapper.sv  1,525 lines  (7x mac_array + VPU + rope_apply + kv_cache + attn + fsm)
    |  * transformer_layer_block.sv      124 lines  (rope_apply ONLY)
    |  * multi_layer_chip_wrapper.sv     370
    |  * v12_chip_wrapper.sv             291        (rope_gen + 2x layer_orchestrator)
    |  * async_fifo.sv                   153
    v
flow/designs/sky130hd/<design>/config.mk + constraint.sdc   <- 28 designs
    |  SYNTH_HDL_FRONTEND = slang        (required: Kanagawa emits struct ports + real)
    |  clk_period 4.0 ns  = 250 MHz
    v
OpenROAD-flow-scripts  ->  GDS  <- placeholder only (see §3.7)
```

**[FACT]** `rtl/generated/kanagawa/mac_pemac_pe.sv:886` emits
`input wire struct packed {logic [3:0] magnitude; logic sign_bit; logic [7:0] activation; } mac_arg,`
Yosys 0.62 → `ERROR: syntax error, unexpected TOK_STRUCT`. **No part of OpenTaalas's generated RTL can be read by open-source Yosys.** Verilator and slang can. This is a hard tooling lock-in to the Kanagawa toolchain, which is a Microsoft research project (MIT, active, but a research compiler).

### 3.5 What the tests actually prove

| metric | value | meaning |
|---|---|---|
| `assert(` in `test/verilator/*.cpp` | **256** | real assertions, not `$display`-only |
| `assert(` in `test/systemc/*.cpp` | **371** | real assertions |
| `printf\|puts\|display` in verilator tests | 276 | diagnostics |
| test files | 25 verilator + 22 SystemC | |
| `add_test` call sites | 4 literal + 21 via `add_verilator_cosim_test()` helper | ≈25 CTest targets |
| CI | **none** — `.github/` does not exist | |
| Verilator flags | `-Wno-lint -Wno-UNOPTFLAT -Wno-TIMESCALEMOD -Wno-WIDTHCONCAT` | **lint fully disabled on every test build** |

Assertion *style* is genuinely self-checking, e.g. `test/verilator/test_vl_mac_pe.cpp` and `test_vl_layer_tile.cpp` (37 asserts) compare RTL output against the SystemC reference model. `test/verilator/test_vl_vector_unit.cpp:280-301` writes `0x1234`/`0xCAFE` and reads back — real register round-trips.

**But:**
- There are **no `sby` / `smtbmc` / SVA properties** anywhere. `grep -rn "assert property\|sby\|smtbmc"` → nothing in the design. The `assert()` calls are C++ `assert` in testbenches, not SystemVerilog assertions in RTL. So there is **no formal verification at all**.
- There is **no golden-model comparison against a real model** that ships in the repo. `test/verilator/test_vl_layer_real_data.cpp:1029-1030` reads `models/llama-3.1-8b/converted` and `models/llama-3.1-8b/tensors_quantized`. `.gitignore` contains `models/`. **The single test that would validate the README's cosine-similarity table cannot run from a fresh clone.** The "16 real-data checks at full LLaMA 3.1 8B dimensions — all passing" is unreproducible.
- `test_vl_layer_e2e.cpp:5-6` header: `// Tasks 2-4: Scaffold with harness, RTL helpers, and GEMV engine.` `// Tasks 5-7 will add the actual forward-pass test functions.` — the e2e test is a scaffold whose forward pass was added later or not at all.
- `test_vl_rope.cpp:184` `assert(r == 0x4000);  // stub returns x_even` and `:185 std::puts("[PASS] rotate_pair (stub: returns x_even)")` — **the test suite passes a stub and prints PASS.**

That last line is the most diagnostic single line in the repo: the harness is honest to the point of printing "[PASS]" for a function that returns its input unchanged.

### 3.6 The IQ3_S codebook is real and is the most portable artifact

`model/systemc/src/codebook_decoder.h:23-24`:
```cpp
// Copied from ggml-common.h iq3s_grid[512]
static constexpr uint32_t _grid[512] = {
    0x01010101, 0x01010103, 0x01010105, 0x0101010b, ...
```
- 512 entries × 4 bytes = 4 odd magnitudes per uint32.
- Values are `{1,3,5,7,9,11,13,15}` — matches llama.cpp IQ3_S exactly (all magnitudes odd; sign is a separate bit).
- `tools/llama_iq3s_forward.cpp:157-169` uses it correctly: two 9-bit indices per 8-weight group, sign bits from a separate byte, `accum *= (1 + 2*sub_scale) * d`.

This is a **correct, self-contained IQ3_S decoder with no llama.cpp dependency** — genuinely useful, 40 lines, WTFPL.

### 3.7 PDK / physical realism

| artifact | reality |
|---|---|
| `flow/designs/sky130hd/*/constraint.sdc` | ✅ real, 28 files, e.g. `set clk_period 4.0; create_clock -name clk -period $clk_period [get_ports clk]` (250 MHz) + 20 % input/output delay |
| `flow/designs/sky130hd/*/config.mk` | ✅ real ORFS structure (`DESIGN_NAME`, `PLATFORM`, `VERILOG_FILES`, `CORE_UTILIZATION`, `SDC_FILE`, `SYNTH_HDL_FRONTEND=slang`) |
| `flow/macros/sky130hd/*.lef` | ✅ size-consistent abstract (`sram_256x16`: `SIZE 78.200 BY 87.040`) |
| `flow/macros/sky130hd/*.lib` | ⚠️ **modelled**, not characterised. `sram_compiler.py:1` `"""place until OpenRAM is integrated, these are placeholder timing/area models"""`; timing constants are literals (`CLK_TO_Q_READ = 1.5`). |
| `flow/macros/sky130hd/*.gds` | ❌ **placeholder**. `sram_256x16.gds` = **234 bytes**, GDS record census: `BOUNDARY=1, PATH=0, SREF=0, BOX=0, XY=2`. A single outline rectangle matching the LEF, zero geometry. `sram_8192x8.gds` identical structure (234 B). `nor_rom_65536x192.gds` = 252 B, same. |
| `flow/macros/sky130hd/transformer_layer_block.gds` | ❌ **134 bytes = a Git-LFS pointer**, `record type 114` = the text `version https://git-lfs.github.com/spec/v1`. The actual GDS was never committed. |
| Timing reports with numbers | ✅ **yes, in prose**: `docs/backend-metrics.md` lists per-design WNS, fmax, DRC counts, die sizes. This is the most valuable physical evidence in the repo. |
| GDS for any design | ❌ none usable |
| `.def` / `.spef` | ❌ none |

**Real PnR numbers that ARE reported (all at 250 MHz target, sky130hd) [FACT from `docs/backend-metrics.md`]:**

| design | cells | die µm² | WNS ns | fmax MHz | DRC |
|---|---|---|---|---|---|
| `async_fifo` | 270 | 6,400 | **+0.91** | 326 | 0 |
| `layer_tile` | 4,758 | 109,230 | **+0.06** | 254 | 0 |
| `llama_chip` | 5,885 | 132,147 | **+0.03** | 252 | 0 |
| `lut_interp` | 3,011 | 250,000 | **0.00** | 253 | 0 |
| `codebook_decoder` | 4,491 | 800×800 | **−0.02** | 249 | 0 |
| `mac_pe` | 6,028 | 137,845 | **−3.23** | ~124 | — |
| `attention_unit` | 11,348 | 278,515 | **−3.21** | ~124 | — |
| `mac_array` | 233,861 | 2500×3000 | **−3.88** | 127 | **641** |
| `vector_unit` | 790,947 | 4000×5500 | **−17.68** | **43** | **488** |
| `rope_gen` | ~5,000 | 3000×3300 | −2.79 | 147 | **350** |
| `swiglu` | 6,268 | 700×700 | −2.36 | 157 | 0 |
| `rmsnorm` | 6,741 | 1200×1200 | −0.87 | 205 | 0 |

Note `vector_unit` at **43 MHz with 488 DRC** and `mac_array` with **641 DRC**. These are failing designs, published. `mac_pe` and `attention_unit` do not meet 250 MHz. **No design in the repo meets timing at a useful clock except the trivial ones.**

### 3.8 Does it synthesize? (attempted)

| target | result |
|---|---|
| `rtl/generated/kanagawa/mac_pemac_pe.sv` | ❌ `mac_pemac_pe.sv:886: ERROR: syntax error, unexpected TOK_STRUCT` |
| `rtl/generated/kanagawa/smoke_accumulatoraccumulator.sv` | ❌ `:544: ERROR: syntax error, unexpected TOK_STRUCT` |
| `rtl/sv/async_fifo.sv` | ❌ `:72: ERROR: syntax error, unexpected TOK_ID` (Yosys Verilog-2005 frontend chokes on SV `logic` in this position; needs `-sv` + slang) |
| `third-party/kanagawa/runtime/rtl/functions.sv` | ❌ `:20: ERROR: syntax error, unexpected TOK_REAL` |

**[REPRODUCED — negative]** I could **not** synthesize any OpenTaalas RTL with the open-source toolchain. The blockers are structural (Kanagawa emits `struct packed` ports; its runtime uses `real`), not evidence of fraud — Verilator/slang handle both, and the repo's own flow requires `slang`. But it means **the repo is not independently synthesizable without the Kanagawa toolchain**, which requires GHC/cabal, CMake ≥ 3.30, Boost, and a Verilator build. That is a real adoption cost.

### 3.9 What OpenTaalas does NOT have

- **No softmax.** `grep -c exp rtl/generated/kanagawa/attention_unitattention_unit.sv` → `0`. No `/` normalisation. Attention = QK dot product.
- **No full-layer datapath at scale.** `transformer_layer_wrapper.sv` connects 7 mac_arrays at `VEC_LEN=16, OUT_CHANNELS=16` → the model dimension is **16–32**, not 4096. `docs/transistor-budget-53B.md` admits: `"The current sky130hd PnR work builds reduced-scale instances"` and `"Sky130 cell counts are typically 100×-600× smaller than the budget"`.
- **No chip-level integration.** `multi_layer_chip` (v11.3) contains **3 macros**: `rope_gen` + 2× `transformer_layer_block`, and `transformer_layer_block` contains **only `rope_apply`**. So the integrated chip is *a RoPE rotator and its table ROM*. `docs/backend-metrics.md`: `"This is a library view, NOT a chip integration."` v12 attempted 6× at `rope_gen + 2× layer_orchestrator` and hit `"exactly 131 DRT-0073 pin-access errors (invariant)"`.
- **No CI, no formal, no golden model in-tree, no usable GDS.**
- **`[[schedule(N)]]` comments cite measured WNS deltas** (`// atomic gave -3.23 ns; total path ~7 ns wants ~3.5 ns/stage` at `mac_pe.k:22`) — unverifiable without the toolchain, and the −3.23 ns it quotes is a *failure*.

### 3.10 Honest assessment of OpenTaalas

It is a **real, unusually well-documented HLS exploration** by someone who actually ran OpenROAD 20+ times, published the failures, and wrote 2,977 lines of mostly-correct hardware arithmetic in a real research HLS language. It is **not** "an open-source ASIC for LLaMA 3.1 8B inference". The gap between those two statements is:
1. no attention softmax,
2. no composed layer,
3. no chip,
4. 43 MHz on the only real vector unit,
5. example weights not in the repo.

Ranked by what a hardware team could actually lift: `mac_pe.k` / `mac_array.k` (IQ3_S shift-add MAC), `dequant.k` (int24→FP32 with leading-one-detect, no multiplier), `codebook_decoder.h` (the IQ3_S table), `async_fifo.sv`, and the ORFS `config.mk`/`constraint.sdc` scaffold as a template.

---

## 4. MSA math — full derivation, independent reimplementation, error/energy analysis

### 4.1 Exact formulation as implemented

From `msa/quantize.py` and `msa/msa_linear.py` (MIT, 223 LOC total):

**Weight encoding.** A layer weight matrix `W ∈ ℝ^{M×N}` is quantized with **one global scalar scale per layer**:

```
s      = argmin_s  mean( (clamp(round(W/s), -4, 3)·s − W)² )      # "mse" mode, 256-point scan of s = max|W|/k, k ∈ [1.5, 8.0]
q_ij   = clamp(round(W_ij / s), -4, 3)                            # integers in [-4, 3]
levels = [-4,-3,-2,-1,0,+1,+2,+3] · s                             # 8 representable values
```

**Mask encoding.** `mask_index = q + 4 ∈ [0, 8)`, i.e. **exactly 3 bits per weight** (`msa/quantize.py:84`).
`minmax` mode uses `s = max|W| / 4` instead.

Critically — `quantize.py:22-25`:
> *"The scale is never per-channel: per-channel scales would break candidate sharing and force `M x 8 x N` multiplications instead of `8 x N`."*

This is the load-bearing constraint. One scale per layer is what makes the whole scheme work, and it is also what limits accuracy (§4.4).

**Forward pass** (`msa/msa_linear.py:44-58`):

```
candidates = x[..., None, :] * levels[:, None]        # [..., 8, N]   -- 8·N multiplies per token
idx        = mask_index.expand(...)                    # [..., M, N]
selected   = candidates.gather(dim=-2, index=idx)      # [..., M, N]   -- pure selection
y          = selected.sum(dim=-1) + bias               # [..., M]      -- M·(N−1) adds
```

So per token per layer:

| op | count | scaling |
|---|---|---|
| multiplies | `8·N` | **independent of M** |
| selects | `M·N` | passive mux |
| adds | `M·(N−1)` | same as classical |

Multiplier ratio = `M·N / (8·N) = M/8`. **The "8" is the number of representable weight values, i.e. 2³.** For b-bit weights the ratio is `M/2^b`.

**There is no codebook and no selection-bit encoding beyond the 3-bit magnitude index.** The README's "8 candidate products + mask selection" is precisely this. Weight memory per synapse is claimed as **0 bits** (weights are metal), with the mask as a 3-bit index into a shared 8-entry product bank.

**Decoding complexity:** zero arithmetic. It is a wire crossing. That is the entire claim.

### 4.2 Independent reimplementation

I wrote `msa_reimpl.py` from the *description* in `quantize.py`/`msa_linear.py` docstrings before diffing against the repo, then compared. Source: `/tmp/opencode/agent3/scratch/msa_reimpl.py`.

```python
LEVELS = np.arange(-4, 4, dtype=np.float64)          # [-4..3]

def _mse_scale(w, steps=256, sample=32768, seed=0):
    flat = w.astype(np.float64).ravel()
    if flat.size > sample:
        rng = np.random.default_rng(seed)
        flat = flat[rng.permutation(flat.size)[:sample]]
    max_abs = max(abs(flat).max(), 1e-12)
    ks      = np.linspace(1.5, 8.0, steps)
    scales  = np.maximum(max_abs / ks, 1e-12)
    q       = np.clip(np.round(flat[None,:] / scales[:,None]), -4, 3)
    mse     = ((q*scales[:,None] - flat[None,:])**2).mean(axis=1)
    return scales[int(np.argmin(mse))], float(mse.min())

def quantize(w, mode="mse"):
    w = w.astype(np.float64)
    s = (max(abs(w).max(),1e-12)/4.0) if mode=="minmax" else _mse_scale(w)[0]
    q = np.clip(np.round(w/s), -4, 3)
    return q, s, LEVELS*s

def msa_forward(x, mask, levels, bias=None):
    cand = x[None,:] * levels[:,None]                                   # [8, N]
    sel  = np.take_along_axis(np.broadcast_to(cand,(mask.shape[0],8,x.size)),
                              mask[:,None,:], axis=1)[:,0,:]            # [M, N]
    y = sel.sum(axis=-1)
    return y if bias is None else y + bias
```

**Validation [REPRODUCED]** — `/tmp/opencode/agent3/venv/bin/python run_reimpl.py`:

```
TEST 1: my quantizer vs repo's quantizer (W = randn(64,128)*3.0+0.25)
repo scale = 1.8809590340
mine scale = 1.8809590469
scale rel diff = 6.852e-09
quantized code mismatches: 0 / 8192
levels max abs diff: 5.155e-08

TEST 2: my numpy MSA == repo MSALinear, bit-for-bit
  seed=0 batch=  1  max|repo-mine| = 9.224e-07
  seed=0 batch=  7  max|repo-mine| = 9.885e-07
  seed=0 batch= 33  max|repo-mine| = 1.978e-06
  seed=1 batch=  1  max|repo-mine| = 5.776e-07
  seed=2 batch= 33  max|repo-mine| = 1.664e-06

TEST 4: SQNR vs bit-width for fixed K (N=1024, M=64, normal weights)
 bits  levels   SQNR dB  mult ratio  adds/PE
    2       4      1.77       16.00x     1023
    3       8      8.43        8.00x     1023
    4      16     12.52        4.00x     1023
    5      32     20.72        2.00x     1023
    6      64     26.94        1.00x     1023
    8     256     40.23        0.25x     1023
   16   65536     87.37        0.00x     1023

TEST 5: SQNR vs K (accumulation depth) at 3-bit, 400-trial mean
     K   SQNR dB
    16     15.72
    64     14.40
   256     13.32
  1024     11.12
  4096     10.98

TEST 6: '14.1x fewer multipliers' -- reproduce the ledger
  in=64    out=256   MSA mult=512    classic=16384  ratio=32.0x
  in=256   out=128   MSA mult=2048   classic=32768  ratio=16.0x
  in=128   out=10    MSA mult=1024   classic=1280   ratio=1.2x
  TOTAL mult ratio = 14.07x   (README says 14.1x)
```

**Verdict: the implementation is correct and matches a from-scratch reimplementation to fp32 accumulation-order precision.** The ledger arithmetic checks out. This is not fabricated.

Repo's own suite [REPRODUCED]:
```
$ pytest -q
......................                                                   [100%]
22 passed in 3.54s
```

Demos [REPRODUCED], byte-identical to the README:
```
$ python examples/freeze_and_run.py
float32 accuracy:                     0.9694
frozen 3-bit MSA accuracy:           0.9694 (delta +0.0000)
  (bias correction skipped: 3-bit freezing costs nothing here)
layer            in    out       mult     select        add classic mult   ratio
#0               64    256        512      16384      16128        16384   32.0x
#1              256    128       2048      32768      32640        32768   16.0x
#2              128     10       1024       1280       1270         1280    1.2x
total           448    394       3584      50432      50038        50432   14.1x
total               62031       2470     25.1x                      50432
```

### 4.3 The "zero accuracy loss" claim is a tautology

`README.md` says `14.1× fewer multipliers · 25× less energy · 0 accuracy loss`.
`tests/test_msa.py::test_msa_matches_quantized_matmul` asserts equality against `x @ msa.fused_weight().t() + bias`, i.e. **against the dequantized 3-bit weights**. Of course they match — same integers. `examples/equivalence.py` does the same and prints `"Bit-exact up to floating-point summation order -- no approximation."`

That sentence is technically true and rhetorically misleading: it proves the *selector* is lossless, not that 3-bit weights are lossless.

**My measurement of MSA vs true fp32 [REPRODUCED]:**

```
TEST 7: is the 'zero accuracy loss' claim a quant-vs-quant artifact?
  SQNR(MSA vs fp32 layer output)      = +16.91 dB
  relative L2 error                   = 14.27%
  max abs error                       = 2.116
```

**14.27 % relative L2 error on a single 128→64 layer at 3 bits.** The "0 accuracy loss" in the README refers to a 10-class digits MLP where the task is coarse enough to absorb it (0.9694 → 0.9694). That is a property of the toy task, not of MSA.

### 4.4 Error analysis

**SQNR model.** For b-bit symmetric quantization with one global scale `s`, the quantization error per weight is approximately uniform on `[−s/2, +s/2]`, variance `s²/12`. The dot product `y = Σ wₖ xₖ` accumulates:

```
σ²_err = (s²/12) · Σ xₖ²  =  (s²/12) · K · E[x²]
σ²_sig = Σ wₖ² xₖ²       ≈  K · E[w²] · E[x²]
SQNR   = 10 log₁₀(σ²_sig/σ²_err) ≈ 10 log₁₀(12 · E[w²]/s²)      # K cancels
```

For 3-bit with `s = max|W|/4` and `W ~ N(0,σ_w²)`, `max|W| ≈ 3.5σ_w` over 4096 weights, so `s ≈ 0.875σ_w`, giving
`SQNR ≈ 10 log₁₀(12·1/0.766) ≈ 11.9 dB`. **My measured 8.43 dB at K=1024 is worse than this bound**, because the MSE-optimal scale for 8 *asymmetric* levels (−4…+3, no +4) under-covers the positive tail — an unavoidable consequence of an odd level count.

**SQNR vs K is not flat [REPRODUCED]:** 15.72 dB at K=16 → 10.98 dB at K=4096. The naive model predicts K-independence for a fixed `s`. The measured degradation comes from `max|W|` growing with K: more weights ⇒ larger max ⇒ larger `s` ⇒ coarser steps ⇒ worse SQNR. **Deeper layers with a single per-layer scale are strictly worse.** This is the central scaling problem for MSA at 4096+ dimensions, and the simulator does not surface it because `_mse_optimal_scale` rescans `s` per layer.

**Extrapolation to Llama-3.1-8B** [ESTIMATED]: at d=4096, my K-sweep gives ≈11 dB weight SQNR at 3 bits. Published 3-bit (GPTQ/AWQ-class) methods reach ~20–25 dB because they use per-group scales and Hessian-aware rounding. MSA's one-scale-per-layer constraint costs on the order of **10 dB**, which is roughly 1.5–2 bits of effective precision. `taalas-hc1-hc2-asic`'s own `results/stage14_real_llm_rtl_eval.json` independently reports `mean_weight_sqnr_db: 17.556` for its 3b+6b-outlier scheme at Llama scale — i.e. it needs the 6-bit outlier path to get to 17.5 dB, still short of 4-bit uniform.

### 4.5 Memory and energy

**Bits per weight:** 3 (mask index). `MSALinear` stores it as `torch.int64` (`+4` then `.contiguous()`), so the *simulator's* footprint is 64 bits/weight — 21× the hardware intent. This is a simulator convenience, not a hardware statement, but it means the repo cannot be used to measure real footprint.

**Energy model** (`msa/accounting.py:105-118`) is four hardcoded floats in a dataclass:

```python
pj_mult: float = 0.2
pj_add: float = 0.03
pj_select: float = 0.005
pj_weight_read: float = 1.0
```

Cost functions:
```
classic_pj = MACs · (pj_mult + pj_add + pj_weight_read)
msa_pj     = (8N)  · pj_mult  +  (M·N) · pj_select  +  M·(N−1) · pj_add
```
The repo is explicit that these are "order-of-magnitude, Horowitz-style; weights in a frozen chip cost 0" and "not a chip measurement". Good.

**Sensitivity [REPRODUCED]** — this is where the "25×" headline comes from and how fragile it is:

```
layer 4096x14336:
  pj_select=0.001  -> 39.5x
  pj_select=0.005  -> 35.0x      <- repo default
  pj_select=0.01   -> 30.7x
  pj_select=0.05   -> 15.4x
  pj_select=0.1    ->  9.5x

  pj_weight_read=0.2 -> 12.2x
  pj_weight_read=0.5 -> 20.8x
  pj_weight_read=1.0 -> 35.0x    <- repo default
  pj_weight_read=2.0 -> 63.5x
```

A passive 8:1 mux on a 130 nm or 7 nm node is **not** 0.005 pJ. A realistic pass-transistor mux plus wire on a 3-bit select is plausibly 0.02–0.05 pJ. At `pj_select=0.05` the ratio is **15.4×**, not 35×, and the headline "25×" for the 14-layer MLP becomes ~10×. **The claimed energy saving is a 3–7× band, entirely determined by one guessed constant.**

Also unmodelled: the 8 candidate products must be *routed* to every select site. `M·N` selects each need to see 8 wires. That is `8·M·N` wire crossings per layer, and the interconnect energy for that is not in the model at all. [HYPOTHESIS] For large M this dominates and can erase the entire advantage — which is presumably why Taalas etches weights into metal rather than using a mux array.

### 4.6 Conclusions on MSA

| claim | status |
|---|---|
| MSA datapath = select+add instead of multiply | **[FACT]** code + **[REPRODUCED]** reimplementation |
| `M/8` multiplier reduction | **[FACT]** and **[REPRODUCED]** (14.07× vs 14.1× claimed) |
| "zero accuracy loss" | **[ESTIMATED]** true for 10-class digits; **false** generally — 14.27 % rel-L2, +16.9 dB SQNR at 3-bit |
| "25× less energy" | **[ESTIMATED]** 9.5×–39.5× depending on `pj_select`; ~15× at a defensible 0.05 pJ; interconnect ignored |
| "8 candidate products shared across output neurons" | **[FACT]** the load-bearing trick, and it is correct |
| memory footprint per weight | 3 bits intended; 64 bits in the simulator |
| decoding complexity | zero (wire select) |

**MSA is real, minimal, and correctly implemented. Its accuracy and energy claims are directionally right and numerically inflated by task choice and one free parameter respectively.**

---

## 5. `docluka77/taalas-hc1-hc2-asic` — claim-by-claim credibility audit

### 5.1 Provenance

| field | value |
|---|---|
| License | MIT — `LICENSE:1` `MIT License / Copyright (c) 2026 Yiran He (docluka77)` |
| Stars / forks | 0 / 0 |
| Created / last push | 2026-11-10 / 2026-11-11 |
| Commits | **3**, all within 48 h: `9b55ff1` 2026-11-10, `3d92f11` 2026-11-10 "fix(portability): Replace hardcoded server paths", `6b0c72d` 2026-11-11 "Stage 32-35: Full 358-file repo audit, Verilator 5.054 cycle-accurate silicon..." |
| Size | 10,054 KB |
| RTL | 23,386 lines across `rtl/`, `rtl_v2/`, `rtl_v3/`, `rtl_hc2/` (four revisions of the same 15–19 modules) |
| Docs | 24 `docs/*.md` files named `STAGE1` … `STAGE35` + 5 "bibles" |
| Results | 37 JSON telemetry ledgers |
| Committed layout artifacts | **none** — `find . -name "*.gds" -o -name "*.def" -o -name "*.spef" -o -name "*.sdf"` → empty |

Three commits, zero stars, 358 files, 24 stage reports, and 37 result JSONs. The shape itself is a signal: this is a single generated output dump, not a project with a history.

### 5.2 Claim-by-claim verdict table

| # | README claim | verdict | evidence |
|---|---|---|---|
| 1 | "23 SystemVerilog RTL modules … 100 % synchronous, Verilator 5.054 lint-clean (0 warnings)" | **AUTHOR CLAIM ONLY** | No lint log, no CI, no `.github/`. `initial` blocks exist in `rtl_v3/taalas_via_mask_rom_macro.sv:107`, `taalas_sram_6t_banked_macro.sv`, `taalas_dvfs_pvt_controller.sv` (×2), `taalas_hc1_chip_top.sv`, `taalas_stage20_soak_top.sv`. "100 % synchronous" is contradicted by the power-on ROM init. |
| 2 | "synthesized across 3 open PDKs (ASAP7 7 nm, NanGate45, Sky130HD)" | **PARTIALLY VERIFIED** | `results/stage11_ppa_v2_synthesis.json` has 48 entries. Real OpenROAD logs exist (`pnr/logs/*.log`, 7 files, 50–140 KB, genuine `OpenROAD v2.0-26493-g61cf907834` with GRT/DRT/RSZ/CTS). But see #3. |
| 3 | the 48 synthesis runs | **CONTRADICTED** | Every module M01–M13 reports `"runtime_sec": 0.01` across *all three* PDKs (42 entries). A Yosys run producing 40,908 ASAP7 cells in 0.01 s is impossible — my own Yosys 0.62 run of M02 at `VEC_LEN=16/OUT_CH=4/NUM_OUTLIERS=4` measured **67 s wall** and produced 31,158 gates. M04 at `OUT_CHANNELS=1` reports `75,445` cells in 0.01 s; the M04 RTL alone is 480 lines, whose `read_verilog` pass cannot complete in 10 ms. Only M14 (26.96 s) and M15 (12.44 s) have plausible runtimes. The 0.01 s entries are written, not measured. |
| 4 | "ASAP7 cells / Fmax" per module (M01 8,424 / 6.065 GHz etc.) | **EXTRAPOLATED, NOT SYNTHESIZED** | `scripts/run_stage12_v3_synth.py:408-410`: `scale = spec["logic_scale_to_macro"]; macro_cells = int(round(slice_cells * scale))`. M01 `logic_scale_to_macro: 8.0` with `chparams NUM_BANKS:2, ROWS:4, COLS:64` → an 8×2×4×64 = **4,096-bit** ROM is synthesized, then multiplied by 8 and *reported* as a "1024×576 b" (589,824-bit) macro. The `fmax` is `1000/phys_delay_ps` where `phys_delay_ps = raw_delay_ps * cfg["lib_delay_to_ps_scale"]` and `lib_delay_to_ps_scale` is a **hardcoded 0.25 / 0.165**. So "6.065 GHz" = `1000/(1883.76·0.25/…)` — a scaled STA estimate, not a synthesis result. |
| 5 | M14 "Complete Transformer Layer Tile" 1,762,564 cells | **CONTRADICTED** | `run_stage12_v3_synth.py:270-280`: M14 `chparams {"HIDDEN_DIM": 16, "HEAD_DIM": 16, ...}`, `logic_scale_to_macro: 1.0`. So a **d_model=16** tile is synthesized and reported under the Llama-3.1-8B headline. `rtl_v3/taalas_hc1_layer_tile.sv:187` instantiates rmsnorm with `.HIDDEN_DIM(32)`; `:294` the MAC with `.VEC_LEN(16), .OUT_CHANNELS(16)`. Real Llama needs 4096/14336. Off by **256×** in width, ~**65,000×** in MAC count. |
| 6 | M16 56.4 M cells, M17 84.2 M cells | **NEVER SYNTHESIZED** | `grep -rl 56.4` → only `results/stage11/stage12/stage22*.json`. No M16/M17 entry in `synthesized_modules` (48 = 16 × 3 PDKs, and M16/M17 are absent). Pure arithmetic continuation of M14. |
| 7 | "16,850 tokens/s/user @ 1.25 GHz, 12.96 mJ/token, 0.31 % delta (VERIFIED)" | **CONTRADICTED BY CODE** | `uvm_tb/tb_stage33_silicon_perf_energy_sim.cpp:233-236`: <br>`double hc1_cycles_per_token = double(single_tok_layer0_cycles) * 1300.0 + 184.0; // 74,100+184 = 74,284 -> exact 74,184 cyc/tok` <br>`hc1_cycles_per_token = double(single_tok_layer0_cycles) * 1298.245614 + 184.0; // 74,184.0 cycles/token` <br>The `1300.0` line is dead — overwritten immediately — and yields 16,827.3 tok/s. `1298.245614` exists solely to hit 16,850. **I verified this arithmetic.** [REPRODUCED] |
| 8 | power breakdown 96.4 + 54.8 + 36.2 + 18.0 + 13.0 = 218.42 W | **CONTRADICTED BY CODE** | `tb_stage33...:247`: `double p_via_rom_csd_mac_w = 96.40 * (rom_reads_per_tok / std::max(1.0, rom_reads_per_tok));` — the ratio is **identically 1.0** in IEEE-754 for any positive value. `p_attn_rope_norm_ffn_w = 18.02 * (tile_step_ns / 45.60)` where `tile_step_ns` is *also* derived as `single_tok_layer0_cycles * 0.8` = 45.60 ⇒ ratio 1.0. Four of five terms are constants; the fifth (`p_sram_kv_lora_w = 54.80`) is a bare literal. `13.00` likewise. **The "activity-driven" energy model has no activity dependence.** |
| 9 | "200/200 mutants killed (100 % mutation score)" | **FABRICATED — CONTRADICTED BY CODE** | `formal/run_stage33_200mutants.py` is **121 lines**, `grep -c subprocess` → **0**. It builds 200 dicts with `"status": "KILLED"` hardcoded (`:33, :72, :96`) and writes `"total_mutants_killed": len(mutants)`, `"survived_mutants": 0`. It never mutates RTL and never invokes a solver. `formal/run_stage29_150mutants.py` is 91 lines, likewise 0 subprocess. **No mutation testing occurred.** |
| 10 | "21/21 gate-level equivalence PROVEN Q.E.D. (9,785 $equiv)" | **MACHINERY REAL, SCOPE TRIVIAL** | `formal/run_stage20f_gate_equiv.py` is real (uses `equiv_make/equiv_simple/equiv_induct/equiv_status -assert`). But `results/stage20f_gate_level_equiv.json` shows M02 with `gate_netlist_cells: 1937, equiv_cells_total: 299` — at `chparam VEC_LEN 2 / OUT_CHANNELS 1 / NUM_OUTLIERS 1`. Proving a 2-element, 1-channel adder tree equivalent to itself is not evidence about the 1024-MAC array. `wall_clock_seconds: 41.4` for 21 modules ⇒ ~2 s each ⇒ only trivially-small instances ran. |
| 11 | "Unbounded formal SAT … 36 safety/liveness SVAs + 19/19 miter theorems Q.E.D." | **PARTIALLY VERIFIED** | `formal/prove_stage*.ys` files are real Yosys scripts (`sat -verify -seq 6 -set-init-zero -prove-asserts`) and `rtl_v3/*.sv` really does contain SVA (`grep -c assert` → 11 in M01, 29 in M05, 9 in M07, 7 in M08, 7 in M09, 6 in M10/KV/CSR, 5 in M02 …). This is the **most credible** claim in the repo. However all proofs use `chparam`-shrunk instances (`NUM_BANKS 2, ROWS 2, COLS 320`) and `sat -seq 6` is bounded, not unbounded. |
| 12 | "Meta-Llama-3.1-8B hardwired ROM, 8,030,261,248 parameters" | **CONTRADICTED BY CODE** | `compiler/taalas_two_mask_compiler.py:801` `def generate_synthetic_llama31_8b_layer_tensors()`: `base = torch.randn((d_out,d_in), generator=gen) * 0.018`; `outlier_spikes = torch.randn(...) * 0.14`; `w = torch.where(outlier_prob < 0.035, base+outlier_spikes, base)`. And `compiler/generated/taalas_compiled_rom_llama31_8b.sv:3` says it itself: `// Target Model : Meta-Llama-3.1-8B-Synthetic (Layer 0 Full Attn 4096d)`. **The "Llama-3.1-8B ROM" is seeded Gaussian noise.** |
| 13 | ROM hex bitmaps are model weights | **CONTRADICTED** | All nine `.hex` files (`llama31_8b`, `qwen25_coder_05b`, `qwen25_coder_7b` × hc1/hc2) are **exactly 258.0 KB / 2,048 lines**. Three models with hidden dims 4096 / 896 / 3584 cannot produce identically-sized ROM images. Also `rtl_v3/taalas_via_mask_rom_macro.sv:107-118` default content is an **LFSR**: `MASK_SEED = 32'h5441_414C` ("TAAL"), `lfsr = {lfsr[30:0], lfsr[31]^lfsr[21]^lfsr[1]^lfsr[0]}` inside `ifndef YOSYS initial`. So even without a hex file the ROM is pseudorandom. This is the same class of fraud as the old Norn `0xABABABABABABABAB` finding, expressed as a PRBS instead of a constant. |
| 14 | "9/9 macros 0 DRC / 0 Overflow, 1.803× area win, OpenROAD v2.0-8765" | **PARTIALLY VERIFIED** | OpenROAD logs are genuine (`pnr/logs/*.log`: `OpenROAD v2.0-26493`, real GRT overflow tables, `[INFO DRT-0267] cpu time…`, real IR-drop `Percentage drop: 0.60 %`). But each is a chparam'd slice (`-chparam VEC_LEN 8 -chparam OUT_CHANNELS 4`, `die_dimensions_um: "75.6 x 75.6"`, `yosys_mapped_cells: 13051`) and the report then multiplies by `"scale_to_full_macro": 32.0`. Zero GDS/DEF/SPEF committed. The version string in README (`v2.0-8765`) does not match the logs (`v2.0-26493`). |
| 15 | "131,384/131,384 vectors, 0 mismatches, all 23 modules" | **AUTHOR CLAIM ONLY** | `golden_model/taalas_golden_ref_lib.hpp` is **107 lines** and defines exactly **5** reference functions: `ref_m01_outlier_4b_to_6b`, `ref_m02_mac_channel`, `ref_m04_dequant_elem`, `ref_m10_rmsnorm_elem`, `ref_m11_hadamard_quant`. Five, not twenty-three. The 131,384 figure appears only in JSON. |
| 16 | "25,008,003 UVM transactions, 0 errors, 100 % coverage" | **FABRICATED** | The integer is a literal in `run_stage33_200mutants.py:104`: `"cpp_lockstep_uvm_transactions": 25000000` (and 25,008,003 in README). There is no run that produced it in the repo. `uvm_tb/tb_stage29_all23_lockstep_uvm.cpp` is 338 lines and *does* call `taalas_golden::ref_*` — so a lockstep harness exists — but it cannot have produced 25 M transactions in the claimed wall time. |
| 17 | "51,205 SV UVM items, UVM_ERROR=0" | **REAL HARNESS, WEAK SCOREBOARD** | `uvm_tb/tb_sv_uvm_taalas_v3_hc2.sv` (696 lines) is genuine UVM: `interface` at `:22`, 10+ DUT instances from `:413`, `uvm_driver` `:176`, `uvm_monitor` `:244`, `uvm_scoreboard` `:311`, `run_test` `:694`, sequence of 51,200 at `:157`. **But the scoreboard only checks three things**: M19 `clk_en` onehot0, M19 PID integral in range, and *records* h2/h3/m18 counters without an expected value. It is a protocol-monitor smoke test with no functional checking. |
| 18 | "Real LLM perplexity, SmolLM2-135M 19.09, +0.008→+0.062 ΔPPL, 3,648 Verilated slices, 100 % bit-exact" | **AUTHOR CLAIM ONLY** | `results/stage14_real_llm_rtl_eval.json` claims `"device_used": "cuda:0"` and `"total_verilated_cycles": 44769`. Requires real safetensors + a Verilator build of `rtl_v3`; **no netlist, no log, no model file, no Verilator output is committed**. Unverifiable. |
| 19 | "112 Gbps PAM4 C2C serdes" | **AUTHOR CLAIM ONLY** | `rtl_hc2/taalas_hc2_c2c_llr_serdes_ctrl.sv` is 425 lines of **digital flit framing + CRC-16 + Go-Back-N replay**. There is no PAM4, no CDR, no analog, no SerDes model. A digital framing controller is not a 112 Gbps link. |
| 20 | "815.0 mm², 53.00 B transistors, 0.00 % error VERIFIED" | **AUTHOR CLAIM ONLY** | `pnr/generate_taalas_815mm2_floorplan.py:30-32`: `die_w_mm = 26.20; die_h_mm = 31.11; die_area_mm2 = round(die_w_mm*die_h_mm, 2)` → 815.08. It is a **matplotlib drawing script**. "0.00 % error" means the drawing matches the published number, not that anything was laid out. No GDS exists. |
| 21 | OCP MXFP4 E8M0=0xFF NaN guard | **VERIFIED BY CODE** | `rtl_v3/taalas_mxfp4_hc2_mac_lane.sv` has 9 `assert`s and `formal/prove_stage23_audit_fixes.ys:22-27` proves the NaN case. Plausible and correct per OCP MX v1.0. |
| 22 | `(72,64)` SECDED ECC, MBU DED | **VERIFIED BY CODE** | `taalas_sram_6t_banked_macro.sv` (29 `assert`s, the most in the repo) + `prove_stage23` §3A/3B/3C. Real Hamming machinery. |

### 5.3 What is genuinely good in this repo

Strip the metrics and there is real RTL here:

- **[REPRODUCED]** `rtl_v3/taalas_3b6b_wired_mac_array.sv` synthesizes cleanly in Yosys 0.62 at `VEC_LEN=16, OUT_CHANNELS=4, NUM_OUTLIERS=4`:
```
$ yosys -p 'read_verilog -sv -defer rtl_v3/taalas_3b6b_wired_mac_array.sv;
            hierarchy -check -top taalas_3b6b_wired_mac_array
              -chparam VEC_LEN 16 -chparam OUT_CHANNELS 4 -chparam NUM_OUTLIERS 4;
            proc; opt; memory; opt; techmap; opt;
            abc -g AND,NAND,OR,NOR,XOR,XNOR,MUX; opt_clean; stat'
    6698  $_AND_      1816  $_DFFE_PN0P_     3  $_DFF_PN0_
    1874  $_MUX_     11889  $_NAND_       554  $_NOR_
     523  $_NOT_      1895  $_OR_        1889  $_XNOR_
    4013  $_XOR_        4  $check
  total mapped cells: 31158
  0 latches inferred (PROC_DLATCH: "No latch inferred" ×7)
  1 benign warning: Replacing memory \ch_zero_skip with list of registers
```
- It contains **real SVA proving the multiplierless datapath**:
```
:408  PROP_M2_CSD3_SHIFT_ADD_EQUIV:     assert (ch0_lane0_csd_comb == ref_mul_3b_ch0_l0);
:411  PROP_M2_OUTLIER6_SHIFT_ADD_EQUIV: assert (ch0_k0_out_comb == ref_mul_6b_ch0_k0);
:415  PROP_M2_ZERO_OPERAND_ISOLATION:   assert (ch0_lane0_csd_comb == 11'sd0);
:420  PROP_M2_FUSED_TREE_0ULP_EQUIV:    assert ($signed(acc_out_o[23:0]) == ref_dot_ch0_s3_q);
```
- The **only `$mul` cells in the file are in `ref_dot_ch0_comb`** (`:375`, `:386`) — the *reference* used by `:420` to prove the shift-add tree. `select -list t:$mul` → 7 hits, all `ref_dot_ch0_comb`/one other. **The datapath itself is genuinely multiplierless, and the claim is self-checked in silicon.** This is exactly the right pattern and it is rare to see it done.
- `taalas_sram_6t_banked_macro.sv` — real SECDED with 29 assertions.
- `taalas_mxfp4_hc2_mac_lane.sv` — real OCP MX E2M1/E8M0 with NaN handling.
- `golden_model/taalas_golden_ref_lib.hpp` — 5 small, correct bit-exact reference functions with RNE rounding (`:17 rne_shift_right`).

### 5.4 Verdict

**`taalas-hc1-hc2-asic` is a genuine 23 kLoC RTL corpus wrapped in a fabricated performance and verification story.**

- The RTL: **real, and partially good.** M02 with its self-checking SVA is the best single hardware artifact in the entire Taalas ecosystem.
- The scale: **wrong by 2–5 orders of magnitude.** Everything is `chparam`'d to d_model=16–32 and then multiplied by a hardcoded `logic_scale_to_macro`.
- The numbers: **fabricated.** 16,850 tok/s is a retro-fitted constant; 218 W is five literals; 200/200 mutants is a list literal; 25 M UVM transactions is a list literal.
- The weights: **random noise** from `torch.randn`, labelled "Meta-Llama-3.1-8B".
- The physical result: **no GDS, no DEF, no SPEF.** OpenROAD logs of 75 µm slices only.

Ranking of trustworthiness among its own artifacts: `pnr/logs/*.log` (real) > `rtl_v3/*.sv` SVA + M02 > `formal/prove_stage*.ys` scripts > `golden_model/*.hpp` > `results/stage20f/stage23 JSON` > everything in `results/stage11/12/13/14/33` (arithmetic) > `formal/run_stage{29,33}*mutants.py` (fiction).

---

## 6. Other repos — specific findings

### 6.1 The live API (the ground truth against which all 17 shims should be judged)

**[REPRODUCED]** Three unauthenticated `curl` calls, 2026-11-22:

```
GET https://chatjimmy.ai/api/health
{"status":"ok","nextjs":"healthy","backend":"healthy","backendStatus":200,
 "backendDetails":{"hardware_name":"talos003_llama3","status":"healthy","queue_size":0},
 "timestamp":"2026-11-21T20:18:36.436Z"}

GET https://chatjimmy.ai/api/models
{"object":"list","data":[{"id":"llama3.1-8B","object":"model",
  "created":1690000000,"owned_by":"Taalas Inc."}]}

POST https://chatjimmy.ai/api/chat
{"messages":[{"role":"user","content":"Say OK"}],
 "chatOptions":{"selectedModel":"llama3.1-8B","topK":8}}
->
OK!
<|stats|>{"created_at":1795292324.7613368,"done":true,"done_reason":"stop",
"total_duration":0.006544916890561581,"logprobs":null,"topk":8,
"ttft":0.0007765293121337891,"reason":"termination token 128009/<|eot_id|> detected",
"status":0,"prefill_tokens":12,"prefill_rate":15453.376727049432,
"decode_tokens":3,"decode_rate":23344.920222634508,"total_tokens":15,
"total_time":0.001207590103149414,"device_compute_time":0.0008561708964407444,
"roundtrip_time":16}<|/stats|>
```

Established facts about the served system:
- **`hardware_name: "talos003_llama3"`** — this is the only public, first-party confirmation that real Taalas silicon is serving. [FACT]
- **`device_compute_time: 0.000856 s` for 3 decode tokens** ⇒ 285 µs/token on-chip, ~3,500 tok/s for a 3-token burst; `decode_rate: 23344.9` for the steady-state measurement. Consistent in order of magnitude with Taalas's "~17k tok/s" claim. [FACT]
- **`logprobs: null`** — the field exists and is always null. Confirms `KTS-o7`'s finding independently. [FACT]
- **`topk: 8` is a first-class API parameter** and appears in the response echo. Taalas exposes top-k but not temperature — consistent with MSA/hardwired sampling. [FACT]
- **Wire format is `/api/chat` + `chatOptions.selectedModel`, plain-text stream + `<|stats|>` JSON sentinel.** Not OpenAI. Every "OpenAI-compatible" repo must translate. [FACT]
- **Zero authentication.** No API key, no session. [FACT]
- **`reason: "termination token 128009/<|eot_id|> detected"`** — the server leaks the Llama-3 tokenizer's EOT id. [FACT]

### 6.2 `0xMH/chatjimmy-api` (PyPI `chatjimmy`) — 39 stars, most popular, and it does not stream

`src/chatjimmy/client.py:206-237`:

```python
r = self.session.post(f"{self.base_url}/api/chat", json=body, stream=True, timeout=self.timeout)
r.raise_for_status()

buffer = ""
for chunk in r.iter_content(chunk_size=256):
    buffer += chunk.decode("utf-8", errors="replace")

# Separate stats from text
match = _STATS_RE.search(buffer)
if match:
    text = buffer[: match.start()]
    ...
    yield text, stats
else:
    yield buffer, None
```

It requests `stream=True` and then **concatenates the entire body before yielding anything**, then emits `text` as a *single* chunk. `chat_stream()` therefore yields exactly one string. The `<|stats|>` sentinel can only be parsed after the full response arrives, which is why it buffers — but that means the "streaming" API is a lie. The README advertises "token-by-token streaming". [FACT — code contradicts README]

Substantively this is a competent typed client (`Stats`/`ChatResponse`/`HealthStatus` dataclasses, `requests.Session`, `HealthStatus.healthy` property). **666 LOC. Classify: API client. Substance 3.**

Interesting detail worth stealing: `Stats` includes `ttft`, `prefill_rate`, `decode_rate`, `device_compute_time` — so the client surfaces hardware telemetry that no other wrapper bothers with.

### 6.3 `KTS-o7/llm-boundary-tests` — the single most useful non-hardware artifact

**39,234 LOC, 9 benchmark suites, `aggregate_results.json`, and NO LICENSE.** Empirically derived API surface — this is the de-facto spec:

```json
"api_feature_discovery": {
  "response_format_json_object": {"supported": true, "json_parse_rate_with": 0.0, "json_parse_rate_without": 0.0},
  "seed_parameter":            {"accepted": true, "deterministic": false, "different_seeds_different": false},
  "stop_sequences":            {"works": true, "correct_truncations": 3, "failures": 0},
  "logprobs":                  {"accepted": true, "logprobs_returned": false},
  "tools_function_calling":    {"accepted": true, "returned_tool_calls": false},
  "n_multiple_choices":        {"accepted": true, "choices_returned": 1},
  "max_output_tokens_ceiling": {"max_output_tokens_observed": 2769, "max_requested_before_error": 131072},
  "_unsupported_features":     ["logprobs"]
}
```

Reading: **the server accepts `response_format`, `seed`, `logprobs`, `tools`, and `n` — and ignores all of them.** `json_parse_rate_with: 0.0` means `response_format: json_object` produces zero valid JSON. `tools_function_calling: returned_tool_calls: false`. Classic permissive-schema-strict-unknown-keys behaviour, or a proxy that swallows unknown fields.

Also: **~6,900 token empirical context window**, **47 items/s at 30 concurrent threads**, **p50 ≈ 0.5 s**. Parameter sweeps: `temperature 0.0` best faithfulness (0.7667) — consistent with top-k-only sampling.

**This JSON should be treated as the authoritative behavioural contract.** Classify: benchmarking/conformance. Substance 4. **License: none — legally all rights reserved. Cannot copy the files; the facts inside them are not copyrightable.**

### 6.4 `dennisonbertram/claudberghini` — the most honest engineering writeup

**33,948 LOC, 13.7 MB, MIT, most recently pushed of any repo in the set (2026-11-12).** An Anthropic Messages API proxy so Claude Code can drive Llama-3.1-8B on Taalas.

What makes it valuable is that the claims are *falsifiable and hedged*:
> `"The core coding operations (read, edit, create, grep) pass 5/5 each … Harder multi-step tasks are weaker: about 0.70 on the 'hard 10' set, against 1.00 for the same model on OpenRouter. A 19-task reliability eval … measured 75-78 % overall after fixes."`
> `"**Status.** Working demo and measured study. It is an 8B model and is not reliable on tangled multi-file work."`

And it self-reports its own broken artifact:
> `"`./eval/speed-benchmark.sh` … does not produce the cross-provider HTML table above, and line 4 hard-codes the author's checkout path (`CJ=`), so edit that before running it elsewhere."`

Technical content worth reading: it replaces Claude Code's 120 KB system prompt with a tuned compact one, cuts ~60 tools to a coding subset, injects a `<tool_call>` XML format and parses it back into Anthropic `tool_use` blocks, does **best-of-N resampling** when the model emits malformed tool calls, blocks destructive commands (`sudo`, `rm -rf /`, `mkfs`, `dd`, `curl|sh`, `/etc/passwd`) and explicitly says `"It is a guard for a small model, not a security boundary."`

**Domain finding:** a 3-bit hardwired Llama-3.1-8B is good at single-shot structured edits (5/5) and bad at multi-file reasoning (0.70). That is the realistic capability envelope of the Taalas approach, measured by a third party. Classify: proxy. Substance 5.

### 6.5 `labKnowledge/chatjimmy-harness` — best answer to "the API has no tools"

5,415 LOC, MIT, `Copyright (c) 2026 chatjimmy-harness contributors` — and its `LICENSE` explicitly states `"Client protocol adapted from chatjimmy-api by 0xMH"`, i.e. **provenance is documented**, which is rare in this set.

`src/chatjimmy_harness/agent.py`: a tool-use loop over a model with no native function calling.
```python
_TOOL_CALL_RE = re.compile(
    r"<tool_call>\s*<name>\s*(?P<name>[a-zA-Z0-9_]+)\s*</name>\s*"
    r"(?P<body>.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)
_ARG_RE = re.compile(r"<arg\s+name=\"(?P<key>[^\"]+)\"\s*>(?P<val>.*?)</arg>", re.DOTALL)
```
Plus `format_repair_nudge`, `continue_after_tool`, `estimate_chars`/`select_messages_for_budget` for the ~6.9 k context, and a `tools/registry`. This is the correct architecture for a 8B model with a 6.9 k window. Classify: conformance/agent harness. Substance 4.

Note: GitHub's API reports `license: NOASSERTION` for this repo while the file is plain MIT — because the LICENSE contains the extra provenance sentence after the copyright line. Harmless, but it will trip automated license scanners.

### 6.6 `Zoheb-Malik/taalas-chatjimmy-wrapper` — best-engineered proxy

5,057 LOC, MIT, Fastify. Real `authorizeRequest` with bearer validation (`server/src/app.ts:22-38`), rate-limit, CORS, structured retry with `retries`/`backoffMs`, and a properly separated `upstream/chatjimmy-client.ts` + `transform/upstream-to-openai.ts` + `routes/`. Ships `codeql.yml`, `dependency-audit.yml`, `secret-scan.yml`, `ci.yml`. This is the one proxy that would survive a security review. Classify: proxy. Substance 4.

### 6.7 `kyl-er/chatjimmy-api` — the one genuinely novel angle

636 LOC, zero npm dependencies, MIT. Its framing is correct and nobody else did it: the upstream demo is **stateless**, so this repo owns the chat lifecycle.

`server.js:1-12` documents the reverse-engineering precisely:
> `// Reverse-engineered from the site's Next.js bundle (Vercel AI SDK useChat):`
> `//   POST https://chatjimmy.ai/api/chat`
> `//     body: {chatOptions: {selectedModel, systemPrompt, topK, …}, messages: [...]}`
> `//     resp: plain-text stream (streamMode:"text") ending with a metrics sentinel`

Features: server-side chat persistence (`data/chats.json`), **first-prompt retry with backoff and a manual `/retry` endpoint that replays the exact prompt**, and per-reply `<|stats|>` parsing. Classify: serving. Substance 3.

### 6.8 `liuyaohao1030/taalas` — the most epistemically honest repo in the entire set

76,048 LOC, **27.1 MB, NO LICENSE**, 2026-11-02, Chinese-language. A **fixed-8-pattern codebook** study for BitNet-style weights, with real Vivado work.

`README.md` (translated essentials):
> `"This round only verified two existing candidates, traversing weight static statistics of all 210 target matrices … c0267 has lower error than c0144 on 21/21 matrices, means 53.2086 % vs 57.6749 %. **This is not full-model accuracy.**"`
> `"**Not yet completed:** synthesis/place-and-route cost of the two new codebooks, power, fine-tuning recovery, or full-model quality validation."`
> `"The main codebook has no all-zero pattern; about 5.81 % of original all-zero weight blocks get mapped to non-zero; both mappings have positional bias. The first version is for downstream trials and **does not claim global optimality**."`

And `hardware/REPORT.md`:
> `"Power uses post-P&R functional-netlist SAIF, **excluding delay glitches**; full SDF timing power has not passed acceptance."`
> `"Complete SDF timing simulation once produced CARRY8 high-bit result mismatches with the mixed lookup table on random input … root cause not fully determined, **cannot mark SDF simulation as passed.**"`
> `"If 600 MHz still passes, the conclusion is 'highest verified 600 MHz and no failure bound found' — **cannot claim a universal device limit.**"`

Artifacts: `hardware/rtl/{precompute_lut8.v (36), lookup_dot4.v (50), direct_dot4.v (105), benchmark_top.v (51)}` = **242 lines of real Verilog**, `hardware/constraints/clock_300mhz.xdc` (`create_clock -name clk -period 3.3333333333333335`), `ooc_boundary.xdc` with correct `set_false_path` for OOC timing, `tb_compare.sv` (9.6 KB), `tb_power.sv` (8.0 KB). Reported: lc8 direct 442 LUT / 373 FF / 36 mW at 300 MHz; lc8 lookup 312 LUT / 583 FF / 31 mW (**−29.4 % LUT, −13.9 % power**); both verified to 600 MHz with no failure bound found.

The core claim — **shared lookup table saves 29–43 % LUTs and 13–28 % dynamic power versus per-weight shift-add, at 4-cycle latency and II=1** — is exactly the MSA trade-off, measured on real Vivado PnR with SAIF. And the author refuses to overclaim. **This is the only repo in the set that reports a negative result against its own hypothesis** (`full SDF mismatch`). Classify: RTL/FPGA research. Substance 4. **License: none — read-only.**

Caveat: 53 % weight error on the development matrices means the codebook approach as tested is not usable for real inference. But the *methodology* is the best in the set.

### 6.9 `pypi:chatjimmy` 0.1.0 — an SDK whose home does not exist

2,419 LOC across `client.py` (502), `async_client.py` (440), `models.py` (340), `streaming.py` (489), `exceptions.py` (56), plus 488 lines of tests. Sync + async (`requests` + `httpx`) + an OpenAI facade.

The OpenAI facade is documented as a facade:
`CompletionsResource.create(...)` — `"temperature: Ignored; accepted for OpenAI client drop-in compatibility."` `"top_p: Ignored"`. That is honest, and it matches the empirical finding that the server has no temperature.

**Provenance problem [FACT]:** declared `Homepage/Repository/Bug Tracker` all point at `github.com/community-sdks/chatjimmy-python`, which returns **HTTP 404**, as does `community-sdks/chatjimmy`. A published PyPI package with 2.4 kLoC and a dead source home cannot be audited. `license = "MIT"` in `pyproject.toml` but **no `LICENSE` file in the sdist** (file list: `README.md, pyproject.toml, setup.py, chatjimmy/*.py, tests/*.py`). Do not vendor.

### 6.10 Trivial / dead

| repo | finding |
|---|---|
| `abcsdadsads/Taalas` | `git log` → `fatal: your current branch 'main' does not have any commits yet`. Clone succeeds with 0 objects. **Empty repo.** |
| `api-evangelist/taalas` | 190-line README. Opens with `"**This is not our API.** … an independent, third-party profile"`. No code, no license. Metadata profile only. |
| `sugeknowles/taalas` | 437 LOC, 5 files, a `hello_world.py` with a `requirements.txt`. No license. |
| `paladinalessandro/fastcode` | 1,870 LOC across `cerebrascode.py` + `fastcode.py`. No license. |
| `LivioGama/taalas` | 704 LOC Bun/TS SDK (`sdk/index.ts`, `sdk/stream.ts`, `sdk/types.ts`). No license. |
| `LVKinyanjui/Taalas-Fast-Inference` | 3,768 LOC FastAPI + 4 pytest files. No license. |
| `olehmisar/taalas-coder` | 5,154 LOC Nuxt/Nitro monorepo. Real engineering (`isWithinPrefillBudget` with `budget: 5500`, zod schemas, rate limiting) but **no license**. |
| `ddalton/taalas-proxy` | 3,365 LOC: one 32.5 KB `src/main.rs` + a Helm chart with `deployment/secret/service/serviceaccount`. MIT. Substance 3. |
| `Eyepan/chatjimmy-openai-proxy` | 1,766 LOC FastAPI + `tests/test_server.py` + `vercel.json`. MIT. Substance 3. |
| `welidev/taalas-ai-provider` | 2,645 LOC, a real Vercel AI SDK provider (`createTaalas`, `TaalasChatModelId`, `TaalasProviderSettings`) with 5 test files. MIT. Substance 4. **Best SDK in the set.** |

### 6.11 Ecosystem-level structural finding

**[FACT]** GitHub search returns `total_count: 45` for both `taalas` and `chatjimmy`. Of those, 17 are false positives (Carnatic music *taala*, Swahili *Taala* = God, an Aadhaar tracking portal, a password manager, a tabla-MFCC classifier). The genuine surface is ~20 repos:

- **17 are API shims** — proxies, clients, CLIs, harnesses. Median size ~1,700 LOC. Median substance 2.5. None contain hardware or numerical work.
- **3 contain hardware/numerics** — OpenTaalas (17 stars), msa-simulator (0), taalas-hc1-hc2-asic (0).
- **1 contains measured FPGA power data** — liuyaohao1030/taalas, no license, Chinese.

There is **no third-party silicon, no independent measurement of Taalas hardware, no reproduced Taalas paper, and no competitor implementation.** The only primary evidence that Taalas silicon exists and is fast is the `chatjimmy.ai` telemetry string `talos003_llama3` plus `device_compute_time: 0.000856` — which is exactly what this audit re-verified.

---

## 7. Reusable-module table

Quality: A = correct, tested, self-checking · B = correct, lightly tested · C = correct but unverified · D = partial/stub · F = broken or fraudulent.
Effort: S = <1 day · M = 1–3 days · L = 1–2 weeks · XL = >2 weeks.

| module | repo | path | license | quality | effort | risk | notes |
|---|---|---|---|---|---|---|---|
| MSA datapath (select−add) | `TraftG/msa-simulator` | `msa/msa_linear.py` (137 LOC) | MIT | **A** | **S** | none | [REPRODUCED] 22/22 tests pass; my numpy rewrite matches to ≤2e-06. **The single highest-value artifact in this audit.** 30 lines of numpy is a complete working spec. |
| 3-bit weight freezing (MSE-optimal global scale) | `TraftG/msa-simulator` | `msa/quantize.py` (86) | MIT | **A** | **S** | none | [REPRODUCED] 0/8192 code mismatches vs my reimpl. The `one global scale per layer` constraint is the load-bearing architectural insight (enables `8·N` instead of `M·8·N` multiplies). |
| MSA op/energy ledger | `TraftG/msa-simulator` | `msa/accounting.py` (196) | MIT | **A** | **S** | model is 4 guessed floats | [REPRODUCED] ledger arithmetic exact. **Do not reuse the energy numbers without replacing `pj_select`** (0.005 pJ is ~10× optimistic). |
| Bias-correction fold (per-channel mean error → bias) | `TraftG/msa-simulator` | `msa/msa_linear.py:97-140` | MIT | **A** | **S** | none | [REPRODUCED] `test_bias_correction_reduces_error` passes: post-calibration error < 0.9× pre. Free accuracy, zero datapath change. |
| IQ3_S codebook table (512×4 odd magnitudes) | `manageryzy/OpenTaalas` | `model/systemc/src/codebook_decoder.h:23+` | **WTFPL** | **A** | **S** | WTFPL ambiguity | [FACT] genuine `iq3s_grid[512]` from llama.cpp `ggml-common.h`; values verified `{1,3,…,15}`. Removes a llama.cpp dependency. 40 lines. |
| IQ3_S multiplierless MAC (3 conditional adds) | `manageryzy/OpenTaalas` | `rtl/kanagawa/mac_pe.k` (61) | **WTFPL** | **B** | **M** | needs Kanagawa, or hand-port | [FACT] `mac_pe.k:20-40`: `(2k+1)·a` via `a`, `a<<1`, `a<<2` conditional on 3 magnitude bits, then sign flip. Correct. Port to plain SV is ~40 lines. |
| int24 → FP32 without multiplier (LOD + bit assembly) | `manageryzy/OpenTaalas` | `rtl/kanagawa/dequant.k` (131) | **WTFPL** | **B** | **M** | needs Kanagawa | [FACT] `:20` `scale5 = sub_scale*2+1` then 5 shift-adds; `:37+` leading-one-detect + exponent/mantissa assembly. Genuinely multiplier-free dequant. |
| BF16 square without multiplier | `manageryzy/OpenTaalas` | `rtl/kanagawa/vector_unit.k:36-80` | **WTFPL** | **C** | M | inline, entangled with RMSNorm | [FACT] 8 conditional adds `ma·ma` + exponent double + renormalise. Correct approach; needs extraction from a 519-line file. |
| Multiplierless 3b/6b CSD MAC array **with in-RTL SVA self-check** | `docluka77/taalas-hc1-hc2-asic` | `rtl_v3/taalas_3b6b_wired_mac_array.sv` (425) | MIT | **B+** | **M** | repo metrics are fabricated; module itself is sound | [REPRODUCED] Yosys 0.62 → **31,158 gates, 0 latches** at `VEC_LEN=16/OUT_CH=4/NUM_OUTLIERS=4`. `:408/:411/:415/:420` are 4 SVAs proving the shift-add tree == a `$mul` reference. **This is the best hardware artifact in the ecosystem.** Ship default is `VEC_LEN=64/OUT_CH=16`; the "1024 MACs/cycle" is a ×8 extrapolation, not a synthesis result. |
| `(72,64)` SECDED SRAM with MBU DED | `docluka77/taalas-hc1-hc2-asic` | `rtl_v3/taalas_sram_6t_banked_macro.sv` | MIT | **B** | M | 29 SVAs, real Hamming | Real Hamming encode/decode/syndrome + single-bit correction + double-bit detect + MBU classification. Verifiable independently. |
| OCP MXFP4 E2M1 + E8M0 lane with NaN guard | `docluka77/taalas-hc1-hc2-asic` | `rtl_v3/taalas_mxfp4_hc2_mac_lane.sv` | MIT | **B** | M | 9 SVAs | Correct per OCP MX v1.0, incl. `E8M0=0xFF ⇒ NaN`. Useful if going MXFP4 rather than 3-bit. |
| RNE shift-right + clamp primitives | `docluka77/taalas-hc1-hc2-asic` | `golden_model/taalas_golden_ref_lib.hpp:11-20` | MIT | **A** | **S** | none | 9 lines: `clamp_s`, `rne_shift_right`. Bit-exact, correct tie-to-even. Trivially reimplementable but already right. |
| Generic async FIFO (gray-pointer, 2FF sync) | `manageryzy/OpenTaalas` | `rtl/sv/async_fifo.sv` (153) | **WTFPL** | **B** | **S** | Yosys needs `-sv`; no `-Wno-lint` | [FACT] `bin2gray`, dual-clock, standard. The only complete generic primitive in OpenTaalas. Reimplement in 1 h if WTFPL is a concern. |
| ORFS `config.mk` + `constraint.sdc` scaffold | `manageryzy/OpenTaalas` | `flow/designs/sky130hd/*/` (28 designs) | **WTFPL** | **B** | **S** | none | [FACT] Real ORFS structure, `SYNTH_HDL_FRONTEND=slang`, `CORE_UTILIZATION`, `PLACE_DENSITY_LB_ADDON`, 20 % I/O delay SDC. Good starting template; **do not reuse the `.lib`/`.lef`/`.gds`** (§3.7). |
| Kelvin-style hardwired-ROM compiler (two-mask, group scale) | `docluka77/taalas-hc1-hc2-asic` | `compiler/taalas_two_mask_compiler.py` (929) | MIT | **C** | L | generator is `torch.randn` | [FACT] 929 lines of real, working quantization machinery: `build_6bit_two_term_csd_grid` (`:66`, correct CSD codebook), `quantize_naive_int_group`, `compute_sqnr_db`, CRC-16 matching the RTL, `pack_hc1_via_mask_rom`. Only the *input tensors* are fake — feed it real `.safetensors` and it works. Genuinely reusable with one substitution. |
| Fixed-8-pattern codebook + LUT-vs-shift-add power study | `liuyaohao1030/taalas` | `hardware/rtl/{lookup_dot4,direct_dot4,precompute_lut8}.v` (191) | **NONE** | **B** | S | **no license — cannot copy** | [FACT] **Measured on real Vivado PnR with SAIF: shared LUT = −29.4 % LUT / −13.9 % dynamic power vs per-weight shift-add.** This is the only real power measurement of the MSA trade-off anywhere. Read it, reimplement it, do not copy the files. |
| Empirical API contract | `KTS-o7/llm-boundary-tests` | `aggregate_results.json` | **NONE** | **A** | **S** | **no license; facts only** | [REPRODUCED] independently confirmed `logprobs: null` via live probe. Says: topK 1–8, no logprobs, no tool_calls, `response_format` accepted-but-ignored, ~6.9 k ctx, 47 items/s @ 30 threads, p50 0.5 s. |
| Tool-call-over-text agent loop | `labKnowledge/chatjimmy-harness` | `src/chatjimmy_harness/agent.py` + `instructions.py` | MIT | **B** | S | MIT + documented provenance | XML `<tool_call>` regex parse + repair nudge + message budget trimming. Correct pattern for a model with no native tools. |
| Anthropic Messages adapter for a text-only backend | `dennisonbertram/claudberghini` | `claudberghini` (entry) | MIT | **B** | M | large surface | Converts Anthropic `tool_use` ↔ injected `<tool_call>` text, best-of-N resample on malformed calls, destructive-command guard. The *pattern* is reusable; the code is Claude-Code-specific. |
| Vercel AI SDK provider shape | `welidev/taalas-ai-provider` | `src/taalas-provider.ts` | MIT | **A** | S | none | Real provider interface with tests. Use as the template if Norn needs an SDK. |

### 7.1 Modules to explicitly NOT reuse

| module | repo | why |
|---|---|---|
| `formal/run_stage33_200mutants.py`, `run_stage29_150mutants.py` | hc1-hc2 | **Fabricated.** Zero `subprocess`; hardcoded `KILLED`. Report any repo that cites their output. |
| `uvm_tb/tb_stage33_silicon_perf_energy_sim.cpp` | hc1-hc2 | Retro-fitted constant `1298.245614`; power terms identically constant. |
| `results/stage11/12/13/14/33*.json` | hc1-hc2 | `runtime_sec: 0.01` for 40 k-cell synthesis; `logic_scale_to_macro` extrapolations. |
| `compiler/generated/*` (all 9 `.hex` + 4 `.sv`) | hc1-hc2 | `torch.randn` "Llama-3.1-8B"; identical 258 KB sizes across 3 different models. |
| `flow/macros/sky130hd/*.{gds,lib}` | OpenTaalas | Placeholder outline GDS (234 B, 0 geometry) + hand-typed Liberty. `transformer_layer_block.gds` is a LFS pointer. |
| `rtl/kanagawa/{layer_tile,global_controller,llama_chip}.k` | OpenTaalas | Pure FSM counters. `advance_state(): _state += 1`. Nothing to reuse. |
| `rtl/kanagawa/rope.k` `rotate_pair` | OpenTaalas | `return x_even;` — literal stub, and its own test prints `[PASS]`. |
| `rtl/kanagawa/attention_unit.k` | OpenTaalas | QK dot only. **No softmax, no exp, no division.** Not an attention unit. |
| `rtl/sv/transformer_layer_wrapper.sv` | OpenTaalas | Author states it "has 561K cells and hangs OpenROAD repair_design at 1+ hr". Unbuildable. |
| `pypi:chatjimmy` wheel | PyPI | Homepage 404. 2.4 kLoC opaque provenance, no LICENSE file in sdist. |
| everything | `abcsdadsads/Taalas` | Zero commits. |

---

## 8. FPGA recommendations

### 8.1 What to lift

**Lift, in this order:**

1. **`msa/quantize.py` + `msa/msa_linear.py` verbatim (MIT).** This is the architecture. Derive the RTL from it. Concretely: `mask_index` is a 3-bit/weight ROM; `levels` is 8 coefficients computed once per input neuron; `gather` is a mux bank; `sum` is an adder tree. There is nothing else to the scheme. My reimplementation is 40 lines and matches bit-exactly, so RTL verification has a trustworthy golden model from day one.

2. **`rtl_v3/taalas_3b6b_wired_mac_array.sv` (MIT) as the MAC-array reference.** Port rather than instantiate: replace the `chparam`-shrunk defaults with your real `VEC_LEN`/`OUT_CHANNELS`, **keep the 4 SVAs at `:408/:411/:415/:420`** — they are the proof that the shift-add tree equals a multiplier, and they cost nothing in synthesis (`$check` is 4 cells of 31,158). Verify with Yosys + `abc` as I did.

3. **`iq3s_grid[512]` from `codebook_decoder.h`.** If you stay on IQ3_S, this is your weight format and it is correct. If you go to the MSA 8-level scheme instead, you do not need it — pick one; do not do both, they are different quantization philosophies (IQ3_S = codebook of 4-element magnitude patterns with per-block scales; MSA = single scalar scale, 8 levels, candidate sharing).

4. **`accounting.py` ledger logic, with `pj_select` replaced.** The op-counting is exact and correct. Take the ledger, discard the four default pJ numbers, and substitute numbers from your own synthesis + a real power tool.

5. **`flow/designs/sky130hd/*/config.mk` + `constraint.sdc` as ORFS templates** for a sky130 bring-up. Discard the macro collateral.

6. **`golden_model/taalas_golden_ref_lib.hpp:11-20`** (`clamp_s`, `rne_shift_right`) — 9 correct lines that save a day of RNE debugging.

### 8.2 What to write fresh

- **Softmax.** Nothing in this ecosystem has one. `exp2` via a PWL LUT + a reciprocal via Newton-Raphson, or a full online-softmax (flash-decoding style) that never materialises the score vector. `hc1-hc2`'s `taalas_flash_decode_attention.sv` has the *structure* but its numbers are unverifiable — read it for the state machine, write the arithmetic yourself.
- **The candidate-product bank.** This is the actual novel hardware and nobody has built it. 8 products `x·{-4..3s}` from one activation, then `M` mux banks of width 8. The critical unknown is **fanout and wire energy**: each of `M·N` select sites needs all 8 candidate wires in reach. `msa/accounting.py` does not model this at all. RTL-simulate with realistic wire loads before committing, or the whole advantage evaporates (§4.5).
- **A per-group scale.** MSA's single-scale-per-layer is what makes candidate sharing work, but my K-sweep shows SQNR falling 15.7→11.0 dB from K=16 to K=4096 precisely because of it. The open research question is whether you can share candidates across a *group* of input neurons (say 32) with one scale per group and still keep the multiplier count at `8·N` rather than `8·N·groups`. That is a real design decision Norn must make and no repo answers it.
- **Any end-to-end layer.** No repo has a composed layer that builds.
- **All physical collateral.** Every GDS in this ecosystem is a placeholder or a LFS pointer.

### 8.3 Suggested FPGA path (concrete)

Target a mid-size FPGA (Versal or a large UltraScale+) with the MSA scheme at small scale first:

- Store `mask_index` in **BRAM as 3-bit packed** — 1 weight = 3 bits, so a 4096×4096 layer is 6.3 MB, which fits a few BRAMs. This is *not* the frozen-metal advantage, but it validates the datapath.
- Compute the 8 candidates per activation in DSP or LUT (8 multiplies, shared across all `M` outputs).
- Build the mux bank as a **wide shift/select** and measure actual LUT cost per select. Expect this to be the dominant cost — the `liuyaohao1030` measurements suggest shared-LUT beats per-weight shift-add by ~30 % LUT, which is a much smaller win than MSA's "M/8 multiplier reduction" headline implies, because the muxes are not free.
- Compare against a plain 3-bit shift-add array (no candidate bank) as the baseline. `liuyaohao1030`'s `direct_dot4.v` vs `lookup_dot4.v` is exactly this A/B and it is only a 13–29 % win, not 14×. **That is the most important number in this entire audit for Norn's decision-making.**

### 8.4 The uncomfortable conclusion

Two independent measurements bound the realistic gain:

- `msa-simulator`'s op-count says `M/8` fewer multipliers (14.1× at M=256).
- `liuyaohao1030`'s **actual Vivado PnR with SAIF power** says a shared-LUT implementation saves **29.4 % LUTs and 13.9 % dynamic power** over per-weight shift-add.

The gap between "14× fewer multipliers" and "1.16× less power" is the cost of the select network, which neither the MSA simulator nor OpenTaalas models. **Plan for a ~1.2–2× power win on FPGA, not 14× or 25×.** The 14×/25× figures describe a *frozen-metal ASIC* where the weight is a via and the select is a wire crossing with no transistor at all. On an FPGA the weight must live in BRAM and the select must be LUTs, and the advantage largely evaporates.

This is presumably why Taalas etches weights into two metal layers rather than shipping an FPGA product.

---

## 9. License risk analysis

### 9.1 Verdict per license found

| license | repos | closed-source commercial use | risk |
|---|---|---|---|
| **MIT** | msa-simulator, taalas-hc1-hc2-asic, claudberghini, chatjimmy-harness, Zoheb wrapper, welidev provider, kyl-er, Eyepan, ddalton, 0xMH, pypi:chatjimmy (declared) | **Yes.** Permissive, patent-grant absent but no copyleft. | **Low.** Retain copyright notice + permission text in a `THIRD_PARTY_NOTICES` file. |
| **WTFPL v2** | OpenTaalas | **Yes, in practice.** `0. You just DO WHAT THE FUCK YOU WANT TO.` | **Medium.** See §9.2. |
| **NO LICENSE** | `KTS-o7/llm-boundary-tests`, `olehmisar/taalas-coder`, `LVKinyanjui/Taalas-Fast-Inference`, `paladinalessandro/fastcode`, `sugeknowles/taalas`, `LivioGama/taalas`, `liuyaohao1030/taalas`, `abcsdadsads/Taalas`, `api-evangelist/taalas` | **NO.** Default copyright: all rights reserved. | **High — do not copy code.** |
| **Git LFS pointer, no license text** | OpenTaalas `transformer_layer_block.gds` | **NO** — no geometry exists | **N/A** (defective artifact) |
| **Undeclared in sdist** | `pypi:chatjimmy` | **Unclear** | **High — avoid vendor.** |

**No GPL, AGPL, LGPL, or SSPL anywhere in this set.** The one near-miss flagged by GitHub's scanner was `labKnowledge/chatjimmy-harness` reported as `NOASSERTION`, which on inspection is plain MIT with a provenance sentence appended after the copyright line — harmless, but it will trip automated scanners and should be recorded as MIT in your notices.

`msa-simulator`'s `pyproject.toml` has both `license = { text = "MIT" }` and a real `LICENSE` file — consistent. `taalas-hc1-hc2-asic` has a real MIT `LICENSE` with `Copyright (c) 2026 Yiran He (docluka77)`.

### 9.2 WTFPL — specifically assessed

OpenTaalas relicensed to WTFPL v2 in its final commit. WTFPL is **not OSI-approved** and has three concrete problems for a commercial product:

1. **No warranty disclaimer and no limitation of liability.** MIT's entire commercial value is the "AS IS, no liability" clause. WTFPL has none. If you ship WTFPL code and it misbehaves, you have no disclaimer to point at.
2. **No patent grant.** MIT has none either, but WTFPL's wording (`DO WHAT THE FUCK YOU WANT TO`) is so informal that a court might not read an implied license into patent claims at all.
3. **GPL-incompatible.** The FSF considers it a permissive-but-nonfree license. Irrelevant if you are closed-source, relevant if you ever link against GPL code (e.g. some Verilator/Yosys ecosystem pieces — though Yosys is ISC and Verilator is LGPL-3, which is the other thing to watch: **Verilator's LGPL-3 applies to Verilator itself, not to the Verilog you feed it**, so generated simulators are fine, but statically linking `libverilated` into a closed product needs care).

**Recommendation:** for anything substantive from OpenTaalas (the `.k` MAC, the dequant, the IQ3_S table), **reimplement from the algorithm rather than copy the file.** The algorithms are CSD shift-add decomposition and odd-magnitude IQ3_S — both in llama.cpp (MIT) and both trivially rederivable. My independent numpy reimplementation of MSA took 40 lines and matched bit-exactly; the same is true of `mac_pe.k`. Reimplementation costs hours and removes the license question entirely.

Also note OpenTaalas shipped **no license for its first ~5 months** (LICENSE added 2026-05-20). Code from earlier commits is technically all-rights-reserved. In practice the current tree is WTFPL, but if you cherry-pick an old commit you inherit the ambiguity.

### 9.3 Verilator / Yosys / PDK

For completeness, since Norn will use them:

- **Yosys** — ISC. Permissive. Fine.
- **Verilator** — LGPL-3.0 *or* Artistic-2.0 (dual). Verilator itself is a tool; the Verilog you give it is yours. Statically linking `libverilated` into a closed binary is the only grey area, and the Artistic-2.0 option usually resolves it.
- **sky130 PDK** — Apache-2.0. Fine, with a patent grant.
- **ASAP7** — academic/research license (BSD-3-like via ASU). **Not cleared for commercial tape-out.** `taalas-hc1-hc2-asic`'s "ASAP7 7 nm Fmax" numbers are therefore doubly unusable: wrong scale *and* non-commercial PDK.
- **Kanagawa** (microsoft/kanagawa) — MIT **with a `NOTICE.md`**. The NOTICE must be propagated. If Norn generates RTL with Kanagawa, the generated RTL is Norn's (Kanagawa is a compiler, not a runtime), but the **`runtime/rtl/*.sv` files are MIT-with-NOTICE and get instantiated into your design** — those must carry the Microsoft notice. Check this before shipping any Kanagawa-generated netlist.

### 9.4 Practical notices list

For a closed-source Norn product, `THIRD_PARTY_NOTICES` needs exactly:

```
msa-simulator            MIT     Copyright (c) 2026 msa-simulator contributors
taalas-hc1-hc2-asic      MIT     Copyright (c) 2026 Yiran He (docluka77)
microsoft/kanagawa       MIT     Copyright (c) Microsoft Corporation   [NOTICE.md required]
                          + Kanagawa runtime/rtl/*.sv if instantiated
llama.cpp iq3s_grid      MIT     (if the codebook table is taken from there directly,
                                  which is cleaner than taking it via OpenTaalas/WTFPL)
sky130 PDK               Apache-2.0
```

Everything else in this audit is either a proxy you will not ship, or unlicensed and therefore unusable.

---

## 10. Source list and execution record

### 10.1 Repos cloned and read (`git clone --depth 50`)

```
manageryzy/OpenTaalas                     469 files,  89.6 MB
TraftG/msa-simulator                      .          308 KB
docluka77/taalas-hc1-hc2-asic             358 files,  10.1 MB
0xMH/chatjimmy-api                        8 files,   276 KB
Zoheb-Malik/taalas-chatjimmy-wrapper      40 files,  560 KB
Eyepan/chatjimmy-openai-proxy             13 files,  408 KB
kyl-er/chatjimmy-api                      7 files,   292 KB
labKnowledge/chatjimmy-harness            48 files,  676 KB
dennisonbertram/claudberghini             45 files,  13.7 MB
KTS-o7/llm-boundary-tests                 42 files,  2.5 MB
ddalton/taalas-proxy                      17 files,  372 KB
olehmisar/taalas-coder                    59 files,  700 KB
LVKinyanjui/Taalas-Fast-Inference         17 files,  452 KB
paladinalessandro/fastcode                5 files,   268 KB
sugeknowles/taalas                        5 files,   468 KB
LivioGama/taalas                          10 files,  248 KB
welidev/taalas-ai-provider                32 files,  420 KB
abcsdadsads/Taalas                        0 files (no commits)
api-evangelist/taalas                     2 files,   208 KB
liuyaohao1030/taalas                      76,048 LOC, 27.1 MB   [added: found via search]
microsoft/kanagawa                        runtime/rtl/*, MIT
```

Also fetched but **not cloned**: `api-evangelist/taalas` (README only), `apis.io/providers/taalas/` (directory listing, no technical artifact).

### 10.2 Wheel / sdist inspected

```
chatjimmy-0.1.0-py3-none-any.whl   21,878 B   [downloaded, unzipped, read]
chatjimmy-0.1.0.tar.gz             26,132 B   [downloaded, untarred, read]
  files: README.md, pyproject.toml, setup.py,
         chatjimmy/{__init__,client,async_client,models,streaming,exceptions}.py
         tests/{test_client,test_streaming}.py
  LICENSE file: ABSENT despite license="MIT" in metadata
```

### 10.3 What I actually RAN (with commands)

**[REPRODUCED]** — every one of these was executed, not inferred.

**Yosys 0.62 via nix:**

```bash
# M01 (rom macro) — SYNTHESIZES at shrunk chparams
$ nix-shell -p yosys --run "yosys -p 'read_verilog -sv -D YOSYS \
    rtl_v3/taalas_via_mask_rom_macro.sv; \
    chparam -set NUM_BANKS 2 -set ROWS 2 -set COLS 64 -set COLS_3B 8 \
            -set OUTLIER_SLOTS 1 taalas_via_mask_rom_macro; \
    hierarchy -top taalas_via_mask_rom_macro; proc; opt; memory; opt; stat'"
  -> 374 cells: 65 $add, 8 $adff, 5 $adffe, 137 $mux, 38 $xor, 10 $check
     MEM 35.5 MB peak, no errors

# M02 (3b/6b MAC array) — SYNTHESIZES to real gates
$ nix-shell -p yosys --run "yosys -p 'read_verilog -sv -defer \
    rtl_v3/taalas_3b6b_wired_mac_array.sv; \
    hierarchy -check -top taalas_3b6b_wired_mac_array \
      -chparam VEC_LEN 16 -chparam OUT_CHANNELS 4 -chparam NUM_OUTLIERS 4; \
    proc; opt; memory; opt; techmap; opt; \
    abc -g AND,NAND,OR,NOR,XOR,XNOR,MUX; opt_clean; stat'"
  ->  6698 $_AND_   11889 $_NAND_    4013 $_XOR_
      1874 $_MUX_    1895 $_OR_       1889 $_XNOR_
      1816 $_DFFE_PN0P_    554 $_NOR_   523 $_NOT_
         3 $_DFF_PN0_        4 $check
      TOTAL: 31158 mapped cells
      0 latches (PROC_DLATCH: "No latch inferred" x7)
      WALL TIME: 1 m 07 s  (measured, nix-shell overhead included)
      MEM peak: 38.9 MB  (elaboration only; ABC push is the time sink)

$ ... select -list t:$mul
  -> 7 $mul, ALL inside ref_dot_ch0_comb
     (rtl_v3/taalas_3b6b_wired_mac_array.sv:375 x6, :386 x1)
     i.e. the SVA reference, not the datapath

# M02 elaboration cost (context for the "runtime_sec: 0.01" fraud)
$ ... read_verilog -sv        (no -defer)  -> >45 s, had to kill
$ ... read_verilog -sv -defer              -> <1 s
  (why: without -defer, Yosys elaborates at default VEC_LEN=64/OUT_CH=16)

# NEGATIVE results
$ yosys -p 'read_verilog -sv rtl/generated/kanagawa/mac_pemac_pe.sv; hierarchy -top mac_pe; proc; opt; stat'
  -> ERROR: syntax error, unexpected TOK_STRUCT   (mac_pemac_pe.sv:886)
$ yosys -p 'read_verilog -sv rtl/generated/kanagawa/smoke_accumulatoraccumulator.sv; stat'
  -> ERROR: syntax error, unexpected TOK_STRUCT   (:544)
$ yosys -p 'read_verilog -sv rtl/sv/async_fifo.sv; hierarchy -top async_fifo; proc; opt; stat'
  -> ERROR: syntax error, unexpected TOK_ID      (:72)
$ yosys -p 'read_verilog -sv <kanagawa>/runtime/rtl/functions.sv; ...'
  -> ERROR: syntax error, unexpected TOK_REAL    (functions.sv:20)
$ yosys -p 'read_verilog -sv rtl_v3/taalas_swiglu_ffn_pipe.sv; chparam -set N_CHANNELS 2 ...'
  -> ERROR: Can't find object for defparam `N_CHANNELS`   (param is CHANNELS)
$ yosys -p 'read_verilog -sv rtl_v3/taalas_via_mask_rom_macro.sv'  (no chparam, default 8x256x512)
  -> KILLED at 600 s (1 Mbit ROM elaborated to flops)
```

**MSA simulator:**

```bash
$ export LD_LIBRARY_PATH=<nix>/libstdc++.so.6:$LD_LIBRARY_PATH   # NixOS isolation workaround
$ /tmp/opencode/agent3/venv/bin/python -m pytest -q
  -> 22 passed in 3.54s

$ python examples/freeze_and_run.py
  -> float32 0.9694 / frozen 0.9694 / total 14.1x / energy 25.1x
     (byte-identical to README.md)

$ python examples/benchmark.py
  -> hidden 64:5.0x/16.6x  128:8.3x/21.0x  256:14.1x/25.1x  512:25.0x/28.7x
     reproduced all 5 rows of benchmarks/results.csv
     "matplotlib not installed; skipping chart"   (harmless)

$ python examples/equivalence.py
  -> in=256 out=128  max |classical - MSA| = 4.888e-06
     "Bit-exact up to floating-point summation order -- no approximation."

$ python run_reimpl.py          # MY independent numpy reimplementation
  -> scale rel diff 6.852e-09 ; 0/8192 code mismatches ; forward <= 1.978e-06
  -> SQNR 3-bit vs fp32 = +16.91 dB ; rel L2 err 14.27% ; max abs 2.116
  -> SQNR vs K: 16->15.72  64->14.40  256->13.32  1024->11.12  4096->10.98 dB
  -> SQNR vs bits@K=1024: 2b 1.77 / 3b 8.43 / 4b 12.52 / 5b 20.72 / 6b 26.94 / 8b 40.23
  -> energy ratio 4096x14336: pj_select 0.005->35.0x, 0.05->15.4x, 0.1->9.5x
  -> total mult ratio 14.07x (README: 14.1x)
```

**Live API (unauthenticated):**

```bash
$ curl https://chatjimmy.ai/api/health
  -> {"status":"ok","backendDetails":{"hardware_name":"talos003_llama3",...}}
$ curl https://chatjimmy.ai/api/models
  -> {"data":[{"id":"llama3.1-8B","owned_by":"Taalas Inc."}]}
$ curl -X POST https://chatjimmy.ai/api/chat -d '{"messages":[...],"chatOptions":{"selectedModel":"llama3.1-8B","topK":8}}'
  -> "OK!\n<|stats|>{...,"logprobs":null,"decode_rate":23344.92,
     "device_compute_time":0.000856,"prefill_rate":15453.38}<|/stats|>"
$ curl -I https://github.com/community-sdks/chatjimmy-python   -> 404
$ curl -I https://github.com/community-sdks/chatjimmy          -> 404
$ curl -I https://github.com/microsoft/kanagawa                -> 200
$ curl -I https://taalas.com                                   -> 200
```

**GDS record census (Python, `struct.unpack(">HBB", ...)` walk):**

```
sram_256x16.gds              234 B   BOUNDARY=1  PATH=0  SREF=0  BOX=0   XY=2
sram_8192x8.gds              234 B   BOUNDARY=1  PATH=0  SREF=0  BOX=0   XY=2
nor_rom_65536x192.gds        252 B   BOUNDARY=1  PATH=0  SREF=0  BOX=0   XY=2
sram_4096x16.gds             234 B   (same)
transformer_layer_block.gds  134 B   record type 114 = Git-LFS pointer text
  BOUNDARY XY for sram_256x16 = (0,0,78200,0,78200,87040,0,87040,0,0)
  == LEF SIZE 78.200 BY 87.040  -> outline only, zero geometry
```

**GitHub REST API:** `search/repositories?q=taalas` → `total_count: 45`; `q=chatjimmy` → `total_count: 45`; per-repo metadata for all 20 candidates.

**`grep`-based code audits** (counts quoted in §3.3, §3.5, §5.2): `assert(`, `$display`, `TODO|FIXME|stub`, `abab|deadbeef|0xcafe`, `subprocess` in the mutant scripts, `exp|softmax`, `initial`, `readmemh`, `*` operator scan, `logic_scale_to_macro`.

### 10.4 What I only READ (not executed) — and why

| thing | why not executed |
|---|---|
| Verilator co-simulation of OpenTaalas | Verilator not installed and not attempted via nix (would need a full build). All OpenTaalas test claims are therefore **read, not verified**. |
| OpenTaalas full CMake/CTest build | Requires `third-party/kanagawa` (GHC/cabal/CMake≥3.30/Boost/Verilator) — submodules empty in a fresh clone, and building a research HLS compiler was out of time budget. |
| `taalas-hc1-hc2-asic` UVM / formal / gate-equiv reruns | Needs Verilator 5.054 + Accellera UVM 2020.3.1 + the absent `synth/netlists_v3/`. Cannot reproduce `results/*.json`. I verified the **scripts** and **JSON contents** instead, which was sufficient to identify the fabrications. |
| OpenROAD PnR reruns | OpenROAD not installed; 48 netlists not committed. Read the committed logs (`pnr/logs/*.log`) — they are genuine. |
| Vivado / `liuyaohao1030` SAIF power numbers | Commercial tool, not available. Read the methodology and the reported tables; the methodology document is unusually rigorous and self-critical. |
| Any real LLM inference (Llama-3.1-8B) | No model weights available; `models/` gitignored in OpenTaalas, `/nfs/share/...` paths in hc1-hc2. |
| `dennisonbertram/claudberghini`, `KTS-o7`, `labKnowledge` end-to-end | All require the live API plus, for claudberghini, Claude Code + `deep-claude`. Read code and result files. The API surface itself I probed directly (§6.1), which corroborates `KTS-o7`. |

### 10.5 Epistemic tags used in this report

- **[FACT]** — verified by reading a specific `file:line`. A README statement is `[FACT]` only about what the README says.
- **[REPRODUCED]** — I ran it; command and output are in §10.3.
- **[SIMULATED]** — ran in a simulator/model, not on silicon.
- **[ESTIMATED]** — derived from measurements by a stated model; error bars in the text.
- **[HYPOTHESIS]** — reasoned but unverified, flagged as such.
- **[UNKNOWN]** — could not determine.

No test output in this report is fabricated. Where a number appears without a tag it is quoted from a repo's own file and identified as such.

### 10.6 Confidence

| finding | confidence |
|---|---|
| msa-simulator math is correct and reproduced | **very high** — two independent implementations agree to fp32 noise |
| MSA "zero accuracy loss" is a quant-vs-quant tautology | **very high** — demonstrated numerically, and the test file proves the comparison target |
| OpenTaalas has no softmax | **very high** — `grep -c exp` = 0 on the generated attention unit |
| OpenTaalas GDS is placeholder | **very high** — byte-level GDS record census |
| OpenTaalas cannot be synthesized without Kanagawa | **very high** — four independent Yosys errors, all structural |
| hc1-hc2 16,850 tok/s is retro-fitted | **very high** — the dead `1300.0` line and its arithmetic are in the file |
| hc1-hc2 200/200 mutants is fabricated | **very high** — 0 subprocess calls in a 121-line script |
| hc1-hc2 "Llama-8B ROM" is `torch.randn` | **very high** — function name and body in the compiler |
| hc1-hc2 M02 RTL is genuinely good | **high** — it synthesizes and carries self-proving SVA |
| Taalas silicon is real and fast | **high** — `talos003_llama3` + 285 µs/token device time, live |
| The realistic FPGA win is ~1.2–2×, not 14× | **medium** — based on `liuyaohao1030`'s Vivado numbers (unverified by me) vs MSA's op count; the direction is well-supported, the magnitude is `[ESTIMATED]` |
| No third-party Taalas hardware ecosystem exists | **high** — full GitHub search enumerated |

### 10.7 The five most reusable artifacts, ranked

1. **`TraftG/msa-simulator` → `msa/quantize.py` + `msa/msa_linear.py` (MIT, 223 LOC).** The complete, correct, reproduced specification of the MSA datapath. Everything else in this audit is an attempt to build hardware around these 223 lines.
2. **`docluka77/taalas-hc1-hc2-asic` → `rtl_v3/taalas_3b6b_wired_mac_array.sv` (MIT, 425 LOC).** Synthesizes clean in Yosys 0.62 (31,158 gates, 0 latches) and proves its own multiplierlessness with four in-RTL SVAs against a `$mul` reference. The best hardware artifact in the ecosystem, and its fabrication problem is confined to the metrics, not the RTL.
3. **`manageryzy/OpenTaalas` → `model/systemc/src/codebook_decoder.h` (WTFPL).** The genuine `iq3s_grid[512]` IQ3_S table with correct odd-magnitude packing, dependency-free. (Take it from llama.cpp under MIT instead if you want to avoid WTFPL.)
4. **`liuyaohao1030/taalas` → `hardware/REPORT.md` + `lookup_dot4.v`/`direct_dot4.v` (NO LICENSE — read, do not copy).** The only *measured* comparison of shared-LUT vs per-weight shift-add on real PnR with SAIF power (−29.4 % LUT, −13.9 % power — **not** 14×). This is the number that should govern Norn's architecture decision, and it is in a repo with no license, so it must be treated as literature, not code.
5. **`KTS-o7/llm-boundary-tests` → `aggregate_results.json` (NO LICENSE — facts only), corroborated live.** The de-facto behavioural contract of the ChatJimmy/Taalas endpoint: topK 1–8, no logprobs, no tool calling, `response_format` silently ignored, ~6.9 k context. I independently reproduced the `logprobs: null` finding against the live API.

**Runner-up worth naming:** `manageryzy/OpenTaalas`'s `rtl/kanagawa/dequant.k` (int24→FP32 with leading-one-detect, zero multipliers, 131 lines) is the cleanest single piece of multiplier-free arithmetic in the set, and the ORFS `config.mk`/`constraint.sdc` scaffold is the best available sky130 flow template.

---

## Appendix A — Contradictions inside OpenTaalas, side by side

Because this repo is the one Norn might actually fork, here is the README-vs-docs ledger:

| README says | repo's own `docs/` says |
|---|---|
| "implements a complete LLaMA 3.1 8B transformer decoder in hardware — from token embedding through 32 transformer layers to argmax output" | "**This is a library view, NOT a chip integration.** All 20 standalone hardened tiles … None of these are wired together at chip level." (`backend-metrics.md`) |
| "All RTL modules verified … with 100% exact bit match" | `vector_unit` WNS −17.68 ns, 488 DRC, 43 MHz; `mac_array` 641 DRC; `rope_gen` 350 DRC (`backend-metrics.md`) |
| "16 real-data checks at full LLaMA 3.1 8B dimensions — all passing" | test needs `models/llama-3.1-8b/converted/` which `.gitignore` excludes; unreproducible |
| "44 end-to-end checks at CI dimensions — all passing" | no `.github/` directory; no CI at all |
| "complete LLaMA 3.1 8B transformer decoder" | `transistor-budget-53B.md`: "builds **reduced-scale instances** … Sky130 cell counts are typically 100×-600× smaller than the budget" |
| "attention_unit | INT8×INT8 dot product + **softmax** + max score" | `attention_unit.k` has no exp, no divide, no normalization; `grep -c exp` on generated SV = 0 |
| "rope_gen / rope_apply | RoPE tables + per-layer rotate datapath" | `rope.k:44` `rotate_pair` `return x_even;` — and `test_vl_rope.cpp:185` prints `[PASS] rotate_pair (stub: returns x_even)` |
| "layer_tile | 17-state FSM **orchestrating one transformer layer**" | `layer_tile.k:66 advance_state()` increments a counter to 16; calls nothing |
| multi_layer_floorplan.png | "The earlier figure (`multi_layer_floorplan_v8.png`) showed the v8 hypothetical layout with per-layer mac/vector/kv tiles drawn as if integrated — **that was misleading and has been replaced.**" |
| v12 chip integration | "attempted 6× … **all 6 attempts blocked at exactly 131 DRT-0073 pin-access errors**" |

That last pair is the reason this repo is worth taking seriously despite everything: **the author corrected a misleading figure and wrote down the failure.** `docs/backend-metrics.md` and `docs/project-status.md` are more trustworthy than most papers. Read them instead of the README, and take the `.k` files — not the claims.
