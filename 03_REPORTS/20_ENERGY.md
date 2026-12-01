# Phase 5 — Energy Model Reconciliation: Why Gate 3 Has Two Answers

**Status: ESTIMATED.** Both models are analytic. No energy was measured; there is
no power meter on this machine.

## 0. The situation

Two energy models were built independently in Phase 5:

| | model | author | provenance of constants |
|---|---|---|---|
| **M1** | `phase4/scripts/agent4_energy.py` | Phase 4 Agent 4 | Horowitz 45 nm table, hard-coded DRAM term |
| **M2** | `scripts/phase5/agent_c_energy.py` | Phase 5 Agent C | `norn.core.energy`, plus clock tree and DRAM refresh |

For the same machine — llama-7b, batch 1, ctx 2048, INT4 — they disagree:

| | control | hybrid | ratio |
|---|---:|---:|---:|
| M1 (Phase 4's convention) | 45.50 mJ | 32.90 mJ | **1.383×** |
| M2 (own-duration, 20 pJ DRAM) | 80.06 mJ | 67.36 mJ | **1.189×** |
| M2 (matched throughput, gated) | — | — | **1.040×** |

Three numbers for one question. None of them is a bug. This document isolates
what each difference is, because **the choice of convention decides whether
Gate 3 passes** and the frozen contract never specified it.

`scripts/phase5/coordinator_energy_reconciliation.py` →
`raw_data/phase5/coord_energy_reconciliation.json`.

---

## 1. Difference 1: a wrong constant (real defect, wrong correction)

Phase 4 hard-codes `dram_bit_j = 5.0e-12` at `agent4_energy.py:307`. The project's
single energy table says **20 pJ/bit**:

```
norn/core/energy.py:124    e_dram_bit = 640.0e-12 / 32   # 20 pJ/bit
```

Phase 4 does not import the table for this term. The constant is **4× too low**.
Agent D found this (finding A11) and was right that it is a defect.

Agent D then applied the correction to the control arm only and reported the
ratio rising 1.3828× → 2.3622×. **That is wrong**, and the arithmetic shows it
immediately: 7.7731e-2 / 2.3622 = 3.291e-2 J, which is the hybrid's *unchanged*
5 pJ total. A constant correction was applied to one arm of a two-arm comparison.

`kv_read_j` is **identical in all three architectures** — measured, per run, in
the artifact: 10,737.4 µJ at 5 pJ/bit, 42,953.6 µJ at 20 pJ/bit, the same in the
control and both hybrid arms. Every architecture must stream the same KV cache
from the same DRAM. Correcting the constant adds the same 32.2 mJ to both:

| config (INT4, R=32, KV spilling) | control | hybrid | ratio |
|---|---:|---:|---:|
| 5 pJ/bit (Phase 4) | 45.50 mJ | 32.90 mJ | 1.383× |
| 20 pJ/bit (the table) | 77.73 mJ | 65.13 mJ | **1.193×** |

So the real effect of fixing the constant is **−13.7%**, not +71%. The defect is
real; the reported direction and magnitude are not. Recorded as
`agent_d_dram_claim_reproduction` with `direction_agrees: false`.

**Consequence:** the "Gate 3 fails at 7B (1.383×)" headline from Phase 4 was
computed with a constant that is 4× too low, and correcting it makes the hybrid
look *worse*, not better. Phase 4's error was conservative in the direction that
flattered the architecture it was evaluating.

---

## 2. Difference 2: the accounting convention (this is the real question)

Phase 4 charges static power over **each arm's own token time**. A design that
finishes in 838 µs pays 838 µs of leakage; the control that takes 1,920 µs pays
1,920 µs. The faster arm is therefore credited for finishing early.

The alternative reading: two machines serving the same workload at the same
rate. The fast one finishes and **idles** — it still leaks. Converter bias can be
gated (a bias current is a switchable current source), but die leakage cannot.

Gate 3's frozen text says:

> "Is the hybrid ≥1.5× more energy-efficient than NVM-resident digital **at
> equal model quality, batch 1**?"

It names equal *quality*. It does not name equal *throughput*, and it does not
say how static power is charged. **Both readings are defensible from the text,
and they differ by a factor of 2.4.** Computing both from M1's own components,
changing nothing but the accounting line:

| weights | dev/w | R | KV | own-duration | matched throughput | matched, no bias gating | area mm² | fits |
|---:|---:|---:|:--:|---:|---:|---:|---:|:--:|
| 4 | 2 | 32 | spill | 1.193 | 1.040 | 0.870 | 448 | ✓ |
| 4 | 2 | 32 | chip | 2.197 | 1.110 | 0.854 | 716 | ✓ |
| 4 | 2 | 128 | chip | 2.892 | 1.263 | 1.164 | 513 | ✓ |
| 8 | 2 | 32 | spill | 1.772 | 1.332 | 1.063 | 535 | ✓ |
| 8 | 2 | 32 | chip | 2.820 | 1.349 | 1.067 | 804 | ✓ |
| **8** | **2** | **128** | **chip** | **3.619** | **1.508** | **1.404** | **601** | **✓** |
| 8 | 8 | 128 | chip | 2.667 | 1.056 | 1.004 | 856 | ✓ |
| 8 | 16 | 128 | chip | 1.975 | 0.755 | 0.728 | 1196 | ✗ |

**The verdict turns on the convention:**

- own-duration accounting → best 3.619×, **PASS**, with 6 of 8 rows passing
- matched-throughput accounting → best **1.508×**, **PASS by 0.008**, exactly one row
- matched, no bias gating → best 1.404×, **FAIL**

Agent C reached the same conclusion from its independent model: "own-mode
1.19×–3.14× depending on KV and precision; gated-mode 1.04×–1.32×."

### The honest statement

**Gate 3 does not pass or fail. It passes under one reasonable accounting
convention by a margin of 0.5%, and fails under another.** Anyone quoting a
single number here is choosing a convention silently. The contract is
under-specified on the exact axis that decides the answer, and that is a defect
in the gate, not in either model.

Under the *strictest* defensible reading the architecture misses 1.5× by 6.4%
(1.404×), while also requiring a 256-level device, 8-bit converters at 1:128, and
≤1 Ω wire segments (`ANALOG_INT8_FEASIBILITY.md`).

---

## 3. Difference 3: what each model omits

Neither model is complete, and the omissions are asymmetric:

| term | M1 | M2 | effect on ratio |
|---|:--:|:--:|---|
| clock tree | not modelled | charged | favours hybrid in M2 (smaller die) |
| DRAM refresh | not modelled | charged | neutral (shared term) |
| converter bias gating | not modelled | modelled | favours hybrid in M2 gated mode |
| SRAM bank conflicts | no charge | no charge | both optimistic |
| crossbar write/program energy | not modelled | not modelled | both optimistic for NAUU workloads |
| mask-ROM programming | n/a (runtime) | n/a | mask ROM has no field write |

`raw_data/.../coord_energy_reconciliation.json` records
`m1_has_clock_tree_parameter: false` — M1 cannot be asked the question at all.
M2 can be asked for its Phase-4-equivalent point, which is how the 1.189× was
produced.

---

## 4. What survives all of it

Across two independently written models, two DRAM constants, three accounting
conventions, a 64× share range and INT4/INT8, these hold:

1. **The hybrid's advantage is not in MAC energy.** M2's decomposition is
   decisive: `ratio_owned = 0.111`. The hybrid's *architecture-owned* cost is
   ~9× the control's. All of the advantage comes from doing less **shared** work
   — reading fewer weight bits, running for less time. Any comparison that
   quotes fJ/MAC is measuring the wrong quantity by ~400×.
2. **KV cache is the dominant term** at ctx 2048 whenever it spills: 10.7 µJ/bit
   – 43 µJ/bit × 268 MB, identical in every architecture. It is 53% of the
   control's dynamic energy and 76% of the hybrid's. No crossbar touches it.
3. **INT8 beats INT4 on the ratio** in every model and every convention
   (+0.84× in M1, +0.57× in M2 own-duration). This is the one place where the
   accuracy requirement and the energy requirement point the same way.
4. **Converter static bias dominates the hybrid's static cost**, and sharing
   reduces it superlinearly without changing dynamic energy. Sharing is a
   first-class design parameter that Phase 4 never named.
5. **ADC FoM is nearly irrelevant** — 0.7% over a 100× range at fixed bias
   (M1), because ADC dynamic energy is 27.7 µJ of 14,144 µJ. What matters is
   converter *bias*, not converter *efficiency*.

---

## 5. Correction to the Phase-4 record

Phase 4's `a4_energy.json` should be read with these caveats, and this document
is the correction of record:

| Phase-4 claim | status |
|---|---|
| 7B hybrid ratio 1.383× at ctx 2048 | arithmetic correct, **constant wrong**; 1.193× at 20 pJ/bit |
| "Gate 3 FAILS at 7B and 13B" | **not supported as stated** — depends on convention; see §2 |
| bit-serial 1.856× vs multibit 1.383× | **artifact**, resolved in `ENERGY_AUDIT.md`; 1.373 vs 1.383 at equal converters |
| KV cache 268.4 MB exceeds 200 MB budget | **confirmed exactly** (D's c4 check) |
| `leakage_w` includes converter bias | **confirmed**, residual 0.0 W (D's c1 check) |
| Gate 3 computed at weight_bits=4 | **confirmed** (D's c2 check, independent re-derivation matches to 1e-9) |

---

## 6. Recommendation

Do not report a single Gate-3 number. Report the pair:

> At 7B, ctx 2048, batch 1: **1.19× (matched throughput, no bias gating) to
> 3.62× (own-duration)** depending on the static-power convention, at INT8.
> Above 1.5× in matched-throughput accounting only for a 256-level device with
> 8-bit converters at 1:128 sharing and a KV cache held on chip on 601 mm².
> The contract does not specify the convention; both are defensible; the
> difference exceeds the margin.

And fix the two constants — `dram_bit_j` and `sram_budget_bytes` — before Phase 6
uses either model again.
