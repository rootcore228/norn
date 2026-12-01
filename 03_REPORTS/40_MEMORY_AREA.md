# Memory Volume vs Silicon Area — the "0.6 die" claim re-derived

**Provenance:** ANALYTIC. Every number below is arithmetic over stated assumptions.
No layout was drawn, no DRC was run, no place-and-route, no yield model, no pad ring.
This is a feasibility calculation, not a die plan.

**Script:** `scripts/phase5/coordinator_memory_area.py`
**Raw data:** `raw_data/phase5/coord_memory_area.json`
**Tests:** `tests/phase5/test_memory_area.py` (12 passing)

---

## 1. Why the claim needed re-deriving

Phase 4 stated that a 7B model at INT8 occupies 7 GB and "0.6 of a die". The brief
(§7 Memory) correctly refuses to accept that without naming the technology. The
problem is that two very different quantities were being reported in the same unit:

| quantity | is it controversial? |
|---|---|
| **Storage volume**: 7e9 params × 8 bits = 7.00 GB | No. Pure arithmetic. |
| **Silicon area**: 0.6 reticles | Yes. Depends on cell, periphery, ECC, and node. |

Reporting the second as if it followed from the first is the error. This note
separates them.

## 2. Storage volume — this part is exact

| model | INT8 | INT4 |
|---|---:|---:|
| 7B | 7.00 GB | 3.50 GB |
| 13B | 13.00 GB | 6.50 GB |
| 100B | 100.00 GB | 50.00 GB |

No assumption enters here. (Phase 3/4 reports quote 112.65 GB for 100B INT8 and
57.8 GB for INT4-inclusive-of-metadata; those figures include ECC and per-tensor
metadata and are therefore *provisioned* sizes, not raw storage. Both are correct
if labelled. The table above is raw.)

## 3. Silicon area — five named technology classes

Cell area is `cell_f2 × F²`. Periphery (row/column decoders, drivers, sense amps,
charge pumps) is given as a **total multiple M**: M = 2.0 means the whole macro is
twice its cell array. ECC differs by writability: a mask ROM is programmed once and
can be repair-mapped at test, so it needs ~1%; a writable array needs ~12.5%.

Data converters are **not** inside M. The energy model charges them separately as
`converter_area_mm2`, and at 1:1 sharing that bank is 97% of the die — folding it
into a storage periphery multiple would double-count it. This distinction is
audit finding D01; see §3a.

| class | cell | F | cell area | M (total) | ECC |
|---|---|---|---:|---:|---:|
| `mask_rom_4F2_28nm` | mask-programmed ROM, no in-array device | 28 nm | 3.136e-3 µm² | 1.2–1.6 | 1% |
| `mask_rom_6F2_28nm` | ROM with access device / diode isolation | 28 nm | 4.704e-3 µm² | 1.2–1.6 | 1% |
| `reram_1T1R_6F2_28nm` | 1T1R ReRAM | 28 nm | 4.704e-3 µm² | 1.5–2.2 | 12.5% |
| `reram_1T1R_10F2_28nm` | 1T1R ReRAM with contacts and margins | 28 nm | 7.840e-3 µm² | 1.5–2.2 | 12.5% |
| `mask_rom_4F2_7nm` | mask ROM, advanced node | 7 nm | 1.960e-4 µm² | 1.2–1.6 | 1% |

Reticle limit: 26 mm × 33 mm = **858 mm²**.

## 3a. Audit D01 — "periphery multiple" had three meanings

This section exists because the first version of this report was wrong, and the
reason it was wrong is a vocabulary defect rather than an arithmetic one.

The repo contained three periphery conventions:

| file | expression | what "2.0" means |
|---|---|---|
| `phase4/scripts/agent4_energy.py:706` | `n * 12 * (20e-9)**2 * 1e6 * 2.0` | total = array × 2.0 |
| `norn/core/architecture.py:166` | `peripheral_overhead: float = 6.0` | total = array × 6.0 |
| this script (before the fix) | `arr * (1.0 + p)`, p ∈ 1.8–2.6 | total = array × **2.8–3.6** |

So the same nominal figure described a multiplier in two files and a fraction
added in the third. Numbers computed under one convention were compared against
numbers computed under another, and that alone produced the 517.5 vs 912.9 mm²
disagreement over whether 7B INT8 fits one reticle.

**Resolution.** A total multiple is now used everywhere, and converters are
excluded from it. The justification is physical: 20–60% overhead (M 1.2–1.6)
is normal for a memory macro with decoders and sense amps; 160–260% overhead
describes a macro that already contains its data converters. Since the energy
model charges converters as their own term, the storage multiple must not.

**Consequence for the earlier verdict.** The first version of this report said
writable 1T1R ReRAM at 6F² does *not* fit one die at 7B/INT8 (1.11 dies, 948 mm²).
That was the double-counted convention. Under the total-multiple convention the
same cell gives **0.64 dies (548 mm²) and fits**. The claim that writable memory
costs the single-die property is **withdrawn**.

What survives, and is narrower: at 10F² — a cell that includes contacts and
margins — 7B INT8 is **1.06 dies (914 mm²)**, so it misses by 6%. That is the one
storage class where the one-die claim fails, and it fails narrowly rather than
categorically. `tests/phase5/test_area_law.py` (10 tests) pins the conventions
and the corrected verdicts; `test_memory_area.py::test_total_area_is_array_times_a_total_multiple`
pins that the two conventions are distinguishable, so the bug cannot return
silently.

## 4. Result — 7B

| precision | technology | array mm² | total mm² | dies | fits one die? |
|---|---|---:|---:|---:|---|
| INT8 | mask ROM 4F² 28 nm | 177.4 | 248.3 | **0.29** | YES |
| INT8 | mask ROM 6F² 28 nm | 266.1 | 372.5 | 0.43 | YES |
| INT8 | ReRAM 1T1R 6F² 28 nm | 296.4 | 548.3 | **0.64** | YES |
| INT8 | ReRAM 1T1R 10F² 28 nm | 493.9 | 913.8 | **1.06** | **no** |
| INT8 | mask ROM 4F² 7 nm | 11.1 | 15.5 | 0.02 | YES |
| INT4 | mask ROM 4F² 28 nm | 88.7 | 124.2 | 0.14 | YES |
| INT4 | mask ROM 6F² 28 nm | 133.0 | 186.2 | 0.22 | YES |
| INT4 | ReRAM 1T1R 6F² 28 nm | 148.2 | 274.1 | 0.32 | YES |
| INT4 | ReRAM 1T1R 10F² 28 nm | 247.0 | 456.9 | 0.53 | YES |
| INT4 | mask ROM 4F² 7 nm | 5.5 | 7.8 | 0.01 | YES |

## 5. Result — 100B

| technology | INT8 total mm² | INT8 dies | INT4 total mm² | INT4 dies |
|---|---:|---:|---:|---:|
| mask ROM 4F² 28 nm | 3,547 | 4.1 | 1,774 | 2.1 |
| mask ROM 6F² 28 nm | 5,321 | 6.2 | 2,661 | 3.1 |
| ReRAM 1T1R 6F² 28 nm | 7,832 | 9.1 | 3,916 | 4.6 |
| ReRAM 1T1R 10F² 28 nm | 13,054 | 15.2 | 6,527 | 7.6 |

The Phase-3 figure of 4.4 dies for 100B INT4 assumed the **4F² mask-ROM** cell; the
ReRAM 6F² case is 4.6 dies at INT4 and 9.1 at INT8. 100B never fits a single die
under any 28 nm assumption tested. (At 7 nm it would be 0.13–0.26 dies, but a
leading-edge custom mask ROM is not procurable for a research project; that row is
indicative of direction only.)

## 6. The answer to the question asked

**"Is 7B INT8 = 7 GB and 0.6 of a die?"**

- 7 GB: **yes, exactly**, for raw INT8 storage without metadata.
- 0.6 die: **approximately, and for several technologies** — 0.29 (4F² mask ROM),
  0.43 (6F² mask ROM), 0.64 (6F² ReRAM). The 0.6 figure lands on writable 1T1R
  ReRAM. It is a property of the technology chosen, not of 7B INT8.

The range across the five classes is **0.02 to 1.06 dies** — a factor of 53. Reporting
a single number without the technology is meaningless.

**And** the load-bearing conclusion is now *stronger* than the first version of
this report claimed: **every named 28 nm storage technology except 10 F² ReRAM fits
7B INT8 on one reticle, including writable 1T1R ReRAM.** The earlier statement that
writable memory costs the single-die property came from the double-counted
periphery convention (audit D01) and is withdrawn. The mask-ROM decision reached in
Phase 3 therefore does **not** rest on area — it rests on read energy and on the
absence of a write path, which are separate arguments.

## 7. What this analysis does NOT establish

1. **No layout.** Cell density is an assumption from the literature, not a drawn array.
2. **No yield model.** A 771 mm² die at 28 nm has a low but nonzero defect density
   cost; the 0.90 figure is gross area, not yielded area.
3. **No routing or power delivery.** A resistive array with 128-wide wordlines needs
   metal, and metal competes with cells for area. The periphery multiple is a proxy
   for this, not a substitute.
4. **No pad ring, scribe lane, or seal ring.** Adds a few percent.
5. **Mask ROM NRE is not modelled.** A mask ROM is programmed at the via/implant
   layer: one mask set per *model version*. Updating the model means a new mask set.
   This is precisely why NAUU exists and why the "mask ROM + small adapter" split is
   the only coherent way to combine cheap storage with updatability — and the NAUU
   budget must therefore be sized against the *whole* model, not a token gesture.
6. **7 nm numbers are indicative only.** Mask ROM at 7 nm has its own problems
   (multi-patterning cost, lower read margin, and no leading-edge foundry will run a
   custom ROM for a research project). The 0.04-die figure is there to show the
   scaling direction, not to be planned against.

## 8. Consequence for the architecture decision

The area arithmetic does not rescue Gate 3, which fails for reasons of *energy per
token*, not *bytes stored*. And, after the D01 correction, it does not supply an
argument for mask ROM either — area alone admits every named 28 nm technology but
10F² ReRAM. Three consequences:

1. **Mask ROM must be justified on energy and on the absence of a write path, not
   on area.** Its real advantages are that a non-writable array needs no write
   drivers, no verify loop and only ~1% ECC instead of 12.5%, and that programming
   is done once at manufacture. Those are read-energy and reliability arguments.
2. **Writable ReRAM at 7B/INT8 is now an open option**, at 0.64 dies. It was
   excluded in the first version of this report on a double-counted area term.
   What still argues against it is the Phase-2/5 device requirement: a writable
   cell must hold 15–255 distinguishable levels, and `can_analog_hold_int8.py`
   shows INT8 needs calibration worth 11.4 dB to get there.
3. **INT4 is not needed for area.** Writable ReRAM fits at INT8 in 0.64 dies. The
   reason to want INT4 was memory volume and NVM read energy, and Gate 1 has now
   closed that door: no 4-bit-family format reaches 1.05 (`QUANTIZATION_REPORT.md`;
   best 4-bit is 1.0697 at 4.6253 b/w, and 5 bits is the cheapest pass at 5.5003).
