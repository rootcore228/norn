# Taalas Inc. — Patent & Hardware Architecture Research

**Agent:** Research Agent #2 of the Norn project
**Date:** 2026-11-22
**Scope:** Full-text reading of the Taalas Inc. patent portfolio (9 families, ~40 publications), reconstruction of the likely whole-chip architecture, and tri-state separation of disclosure vs. inference.
**Method:** every document fetched from `patents.google.com` (server-rendered), description/claims/figures extracted, figures rendered as PNG and read as images where they carried information not in the text. Where a Google page returned HTTP 503 or a Canadian A1 showed bibliographic data only, an alternate route was used (see §10).

**Tagging convention used throughout**
- `[FACT]` — literally present in a patent, cited as `patent ¶NNNN` (US pre-grant/granted paragraph number) or `claim N` or `FIG. N`. Paragraph numbers are the Google `num=` div ids, which match the published PDF numbering.
- `[ESTIMATED]` — my arithmetic. The formula is always shown.
- `[HYPOTHESIS]` — my engineering inference, with the falsifier stated.
- `[UNKNOWN]` — could not be established from the documents.

**Non-goal:** nothing here is a legal conclusion. §8 lists what to ask counsel.

---

## 1. Executive summary

1. `[FACT]` Taalas has **nine distinct patent families**, all filed 2023-10-11 … 2025-08-25, all assigned to Taalas Inc. (Canada), all naming **Ljubisa Bajic** as first inventor, with **Lejla Bajic** and **Dragoljub Ignjatovic** as co-inventors on most. Assignment record for the mesh family: `ASSIGNMENT OF ASSIGNORS INTEREST; ASSIGNORS: BAJIC, LJUBISA; IGNJATOVIC, DRAGOLJUB; BAJIC, LEJLA` (US20250123802A1 legal events, 2024-12-13).
2. `[FACT]` The computational core of the portfolio is one idea, expressed in two alternative embodiments: **do not multiply by the weight — pre-multiply every possible weight value by the input once, then select.** US20250123802A1 does the selection with a **metal connectivity mesh**; US20250225198A1 does it with **an address stored in a ROM cell driving a multiplexer**. These are the only two "compute" patents; everything else is memory, adaptation, or noise.
3. `[FACT]` In the mesh embodiment the storage cell is **one access transistor** — "each readable cell in the set of readable cells consists essentially of an access transistor" (`US20250123802A1` claim 12). The *value* of the weight lives in the **wiring**, not in the cell (`US20250123802A1` ¶0048, ¶0074; FIG. 4, FIG. 6).
4. `[FACT]` The multiplier bank size is `2^n` for `n`-bit weights (`US20250123802A1` claim 4; ¶0045). For 4-bit weights that is 16 multipliers; for 3-bit, 8.
5. `[FACT]` Reconfiguration of a finished chip is done at **back-end-of-line masks**: "the connectivity mesh is configured using back end of line masks such as masks for top level metal … the cost of masks for fabricating different higher level metal layers can be a factor of 10-100 less than the cost of masks for the underlying circuitry" (`US20250123802A1` ¶0051). This is the patent basis for the publicly reported "two metal masks, two months to a new model".
6. `[FACT]` The mask-ROM cell structure is **one transistor, N bit lines routed over its drain, programmed by which vias exist**, with density "limited only by … metal pitch" and explicit numbers: 24 nm pitch at 3 nm node, 20 nm at 2 nm (`US20260150278A1` ¶0041, ¶0051).
7. `[FACT]` Leakage between the un-selected bit lines is blocked by a **counter-doped contact that forms a PN diode in the drain** — built with the same implant as the well/body contact, so no extra process step (`US20260150278A1` ¶0070–0071, FIG. 3).
8. `[FACT]` There is a **second, analog** memory family for higher density: a transistor whose drain (and optionally gate) is mask-wired to one of N regulated supply rails, so the cell stores a *conductivity* rather than a connection (`US12712039B2`, granted 2026-08-18, claims 1/15/22). Readout is charge-sharing into the bit-line capacitance, digitised by a **bank of comparators each biased by the same regulators used to write**, or by a **VCO + counter** (`US12712039B2` claim 6–8, FIG. 7, FIG. 8).
9. `[FACT]` That analog memory is **explicitly noisy and explicitly paired with a neural network**: the decoder is trained on the array (optionally a VAE, with the noise source in the loop) and "the loss function … can also be able to adjust any bias voltages used to store the values" (`US12712039B2` ¶0100). The denoising family states the encoder *increases* dimensionality by 1.5× while the cell stores 3 bits (`US20250028935A1` claim 2–3, ¶0125–0128).
10. `[FACT]` A separate family replaces SRAM with **rings of an odd number of inverters** storing a value as an *oscillation state* — pulse pattern (DOGRAM), pulse count, or pulse width (OPRAM) — operated at or below the sum of the NMOS+PMOS threshold voltages, i.e. ~450 mV (`US20250029671A1` ¶0058, ¶0074).
11. `[FACT]` The commercial model is patented as architecture: a **hard-wired model core** (mask ROM) plus a **programmed fine-tuning portion** (SRAM/DRAM/EPROM) holding a **PEFT/LoRA adapter**, with the core fixed at fabrication and the adapter fixed later (`US20250238726A1` claim 1, 6, 9; `WO2026044403A1` claim 1, 5).
12. `[FACT]` The most commercially interesting claim in the portfolio is a **method**, not a circuit: "fine-tuning the machine learning model to counteract performance degradation … attributable to the first memory set" (`WO2026044403A1` claim 1). It asserts that *training the model against its own chip's memory noise* is the invention.
13. `[FACT]` Weights are addressed indirectly: a small register file holds all *distinct values*, and the big array holds **pointers**; changing the registers changes quantization/bit-width/datatype of the whole model without touching the array (`US20260023566A1` claim 1, 15–18).
14. `[ESTIMATED]` The flat mesh costs `2^b` metal rails per cell. At 8.03e9 weights, 40 nm metal, 54 nm cell height: `b=3 → 138 mm²`, `b=4 → 276 mm²`. This — not transistor count — is why HC1 shipped a 3-bit base type.
15. `[HYPOTHESIS]` No single patent discloses the whole machine. The chip is: mesh-ROM macrocores + `2^b` analog/digital multiplier bank per macro + bit-serial readout into per-lane accumulators + a small writable adapter memory + a hardware denoiser used only on the analog variant. §5 assembles this with the inference chain for each block.

---

## 2. Portfolio map

Nine families. "Type" = publication kind: `A1` application, `B2` granted. Status per Google Patents legal-events (not a legal conclusion).

| # | Representative number | Title | Type | Priority | Filed | Pub | Status | One-line mechanism | Relevance to Norn |
|---|---|---|---|---|---|---|---|---|---|
| F1 | **US20250123802A1** | Large Parameter Set Computation Accelerator Using Configurable Connectivity Mesh | A1 | 2023-10-11 (63/543,728) | 2024-09-13 | 2025-04-17 | Pending | `2^n` hardwired multipliers + metal mesh routing each product to 1-transistor cells | **Core** — the digital table-lookup MAC |
| F1 | CA3307755A1 | same | A1 | 2023-10-11 | 2024-10-11 | 2025-04-17 | Pending | CA counterpart; **bibliographic only, no text served** | Jurisdiction |
| F1 | WO2025076622A1 | same | A1 | 2023-10-11 | 2024-10-11 | 2025-04-17 | **Ceased** (Google label) | PCT; 20 claims identical to US | Jurisdiction |
| F1 | EP4792203A1 | same | A1 | 2023-10-11 | 2024-10-11 | 2026-08-19 | Pending | 20 claims, **word-identical to US** | Jurisdiction |
| F1 | CN122055698A / KR20260088579A / TW202528952A | same | A1 | 2023-10-11 | 2024-10-11 | 2026-05-15 / 2026-06-12 / 2025-07-16 | Pending | same 20 claims, translated | Jurisdiction |
| F2 | **US20250225198A1** | Large parameter set computation accelerator using memory with **parameter encoding** | A1 | 2024-01-10 (63/619,662) | 2025-01-09 | 2025-07-10 | Pending | cell stores an **address**; mux selects the pre-multiplied product | **Core** — the cheaper-wiring alternative |
| F2 | WO2025147771A1 / CN122514749A / TW202538509A | same | A1 | 2024-01-10 | 2025-01-09 | 2025-07-17 / 2026-08-04 / 2025-10-01 | Pending | 24 claims, incl. 4 method claims on mesh configuration | Jurisdiction |
| F3 | **US12712039B2** | Multibit high density read only memory using **multiple reference biases** | **B2 granted** | 2023-07-20 (63/527,825) + 2023-09-25 (63/540,362) | 2024-07-18 | 2026-08-18 (grant) | **Active** | drain/gate of cell wired to one of N LDO rails → analog state, 2–4 bits/cell | Future density (analog), **not** HC1's mechanism |
| F3 | US20250029669A1 | same (pre-grant pub) | A1 | 2023-07-20 | 2024-07-18 | 2025-01-23 | Pending→granted | 31 claims, same text as B2 | — |
| F3 | EP4732280A1 | same | A1 | 2023-07-20 | 2024-07-19 | 2026-04-29 | Pending; exam requested 2026-04-29 | **31 claims; claim 1 broader than US** | See §3.4 comparison |
| F3 | WO2025017539A1 / CN121844381A / KR20260083288A / TW202526959A / CA3299111A1 | same | A1 | 2023-07-20 | 2024-07-19 | 2025-01-23 / 2026-04-10 / 2026-06-05 / 2025-07-01 / 2025-01-23 | Pending | same family | Jurisdiction |
| F4 | **US20260150278A1** | Mask programmable ROM using **shared connections** | A1 | 2024-04-15 (63/634,451) | 2025-04-14 | 2026-05-28 | Pending | 1 transistor; N bit lines over the drain; via = bit; diode blocks leakage | **Core** — the physical ROM cell |
| F4 | WO2025217724A1 / TW202606432A | same | A1 | 2024-04-15 | 2025-04-14 | 2025-10-23 / 2026-02-16 | Pending | same | Jurisdiction |
| F5 | **US20250029671A1** | Integrated random access memory using **inverter loops** | A1 | 2023-07-20 + 2023-11-01 (63/546,920) | 2024-07-11 | 2025-01-23 | Pending | odd ring of inverters; value = oscillation state; ~450 mV supply | Alternative to SRAM for adapter/KV |
| F5 | EP4732279A1 / WO2025017481A1 / CN121889853A / KR20260084591A / TW202507721A / CA3299101A1 | same | A1 | 2023-07-20 | 2024-07-11/16 | 2026-04-29 / 2025-01-23 / … | Pending | 20 claims | Jurisdiction |
| F6 | **US20250238726A1** | Computing architecture with **model core and fine-tuning portion** | A1 | 2023-12-20 (63/613,041) | 2024-12-18 | 2025-07-24 | Pending | mask-ROM base model + writable LoRA/PEFT portion | **Commercial model** |
| F6 | WO2025129343A1 / CN122397025A / TW202536716A / KR20260127431A | same | A1 | 2023-12-20 | 2024-12-18 | 2025-07-03 / 2026-07-24 / 2025-10-01 / 2026-08-21 | Pending | 22 claims | Jurisdiction |
| F7 | **US20250028935A1** | Integrated **denoising neural network** for high density memory | A1 | 2023-07-20 | 2024-07-17 | 2025-01-23 | Pending | encoder/decoder NN around a multivalue array; 1.5× expansion | Only needed for the analog variant |
| F7 | EP4732191A1 / WO2025017536A1 / CN121844320A / KR20260076190A / TW202509929A / CA3299108A1 | same | A1 | 2023-07-20 | 2024-07-17/19 | 2026-04-29 / 2025-01-23 / … | Pending | 24 claims | Jurisdiction |
| F8 | **WO2026044403A1** | Integrated circuit with **fine tuning model parameters for noisy memory cancellation** | A1 | 2024-08-24 (63/686,732) | 2025-08-25 | 2026-03-05 | Pending | retrain the *model* against *this chip's* memory noise | **Highest business risk to Norn** |
| F8 | US20260057301A1 / TW202618615A | same | A1 | 2024-08-24 | 2025-08-25 | 2026-02-26 / … | Pending | 23 claims | — |
| F9 | **US20260023566A1** | Hardware implemented **codebook pointers** | A1 | 2024-07-19 (63/673,669) | 2025-07-18 | 2026-01-22 | Pending | register file of distinct values + cells of indices = codebook | **Cheapest re-quantization trick** |
| F9 | WO2026015986A1 / TW202605592A | same | A1 | 2024-07-19 | 2025-07-18 | 2026-01-15 / … | Pending | 19 claims | — |

**Family-size observation** `[FACT]`: F1–F4 are filed in US/EP/WO/CN/KR/TW (6 jurisdictions). F6–F9 are US/WO/TW/CN only, sometimes without EP or KR. The prosecution budget is concentrated on the two compute patents and the ROM cell — consistent with those being the load-bearing IP.

**Priority-date clustering** `[FACT]`: five of nine families claim priority to **2023-07-20** (provisional 63/527,825). That single day is the conception date of: multibit analog ROM, inverter-loop RAM, denoising NN, and (via 63/546,920, 2023-11-01) the RAM. The mesh family is two months later (2023-10-11, 63/543,728). Reading: the memory primitives came first, the compute architecture second.

---

## 3. Per-patent analysis

### 3.1 F1 — US20250123802A1 · *Large Parameter Set Computation Accelerator Using Configurable Connectivity Mesh*

**Bibliographic** `[FACT]`: App. US 18/884,738, filed 2024-09-13, priority US 63/543,728 (2023-10-11), published 2025-04-17 as A1, status Pending, 20 claims. Inventors Ljubisa Bajic, Dragoljub Ignjatovic, Lejla Bajic. Assignee Taalas Inc. (Canada), assignment recorded 2024-12-13, reel 069577/0951. Family ID 95340448. Siblings: EP4792203A1, WO2025076622A1 (*ceased* per Google), CN122055698A, KR20260088579A, TW202528952A, CA3307755A1.

**Problem stated** `[FACT]` (¶0002–0004): ML matrices have "billions of parameters" and require "billions, if not trillions, of discrete multiplication operations". Meanwhile "the number of bits that are assigned to represent each parameter value is generally limited" — 8-bit gives 256 values, 4-bit gives 16. Hence "it is, by comparison, facile to multiply every possible value of the parameters of the matrix by a number as compared to multiplying every parameter in the matrix by that number." The patent explicitly notes this inverts the normal computational situation ("generally there are far more potential values for an unknown parameter than there are unknown parameters").

**Mechanism, step by step.** This is the load-bearing patent; the mechanism must be stated precisely.

1. A vector of `D` parameters (weights) is fixed at fabrication. The set of *distinct values* the parameters take is `V = {v_0 … v_{2^n−1}}`, at most `2^n` for `n`-bit weights.
2. A bank of `2^n` multipliers is built, each with one **hardwired** operand equal to one `v_i` and one **live** operand `x` (the activation). `[FACT]` ¶0045: "if the parameters were represented by a 4-bit data type there would be a set of 16 multipliers". Claim 4 fixes `cardinality = 2^n`.
3. All `2^n` products `p_i = x · v_i` are computed simultaneously. `[FACT]` ¶0046: the multipliers may output "analog reference voltage or currents", may be "bit serial multipliers", may include "serializers", and may include "amplifiers … trimmed … based on the number of readable cells connected to a given multiplier".
4. A **connectivity mesh** of wires and vias in the metal layers connects the output of multiplier `i` to *every* readable cell whose weight equals `v_i`. `[FACT]` ¶0048: "the connectivity mesh could connect the output of the multiplier to every readable cell associated with a parameter having a value 5." `[FACT]` claim 10: "the connectivity mesh is formed in metal layers of the integrated circuit."
5. The array is read one word line at a time. Each cell's access transistor (its *only* device) connects the mesh rail it sits under to its bit line. `[FACT]` claim 12 ("consists essentially of an access transistor"); ¶0074 and FIG. 4/FIG. 6.
6. The bit line therefore presents `x · v(w)` — the product for that weight — and a sense amplifier digitises it. `[FACT]` FIG. 6 description: pre-charge the read lines, activate word line + bit line, "the voltage on the read lines can be monitored by sense amplifiers".
7. An accumulator or parallel adder sums across the `B` word lines (= the reduction dimension). `[FACT]` claims 13–15; ¶0116: "a parallel adder could operate bit-serially on all of the values being read … to calculate an output vector".

**Computational blocks required** `[FACT]` (claims + FIG. 17): multiplier bank (`2^n`), serializer/amplifier per multiplier, connectivity mesh (metal), 1T cell array, word-line driver + address decoder, pre-charge circuit per read line, sense amplifier per read line (or per bit-line group), deserializer, parallel adder / accumulator, control circuit that sequences word lines and supplies `x`.

**Memory type and cell structure** `[FACT]`: mask-ROM-like, one NMOS access transistor per weight, value encoded as *which of several parallel bit lines is via-connected to the drain*. FIG. 5 shows five cells formed on **the same transistor**: "three of the four bit lines … have been connected to the active area through the introduction of vias … while a fourth bit line has not". FIG. 6 shows the array: shared bit lines per column, shared word line (poly) per row, dummy gates between columns, inter-row spacing "limited only by the minimum allowed distance between adjacent source and drain regions".

**Electrical principles** `[FACT]`: (a) **charge sharing / charge transfer** between the mesh rail and the bit-line capacitance, sensed as a voltage change or as time-to-threshold; (b) for multivalue cells "the final voltage or time it takes to change the voltage on read line 510 can indicate the conductivity of the connection"; (c) diode-clamped connections to stop reverse leakage into un-selected bit lines (¶ on FIG. 6: "The connections between the bit line and bit terminals can include diodes"); (d) optional analog reference levels "from ground to the supply voltage" (¶0046); (e) bit-serial signalling to amortise fan-out.

**Figures** (read as images):
- FIG. 2 — array of readable cells + side table of values (0,1,2,3) + connectivity mesh arrow; shows the same information content as a value-storing array. Redrawn:

```
        side table 205            connectivity         readable cell array 201
      ┌───┬───┬───┬───┐              mesh 207          ┌────┬────┬────┬────┬────┬────┐
      │ 0 │ 1 │ 2 │ 3 │  ──────────────────────────▶  │ 1  │ 1  │ 2  │ 3  │ 1  │ 2  │
      └───┴───┴───┴───┘        (one rail per value)    └────┴────┴────┴────┴────┴────┘
                                                          row 203 selected ────────▶ out "1 1 2 3"
```
- FIG. 3 — complete system: `set of possible parameters 302` (0…15) → `multipliers 306` (16, outputs 0,2,4,…30 for x=2) → `multiplier outputs 308` → `configurable connectivity mesh 310` (labelled "16 address values a–p") → `readable cells 312` (4 × large) → `read circuit 314` → outputs `0 2 4 6`.
- FIG. 4 — one cell: access transistor 402, gate = word line 403, source = bit line 404, drain = mesh 405; the mesh presents `1…64` rails each already multiplied by the input.
- FIG. 5 — the five-in-one-transistor programming figure (vias 505 at metal-1 to active; read line 510 in metal-2 above).
- FIG. 6 — the array: 4 columns × 4 rows per block, pre-charge buffers at bottom, sense amps at top, `Word Line 1/2`, `Bit Lines 601/602`, dummy gates.

**Stated limitations / disadvantages** `[FACT]`: (i) the mesh fan-out is irregular and can be huge — the patent's only mitigation is amplifier/serializer trimming "in a calibration step in which the load on each multiplier is determined" (¶0046); (ii) the multiplier count grows as `2^n`, so 16-bit weights would need 65,536 multipliers (¶0045) — the scheme only works at 2–8 bits; (iii) the model is frozen into masks, so a new model needs new masks (¶0013, ¶0051); (iv) the design is only efficient when `C ≫ B`, i.e. wide layers with small activation batches (¶ on FIG. 9).

**Stated advantages** `[FACT]`: multiplication count collapses from `B·C` to `2^n·B` — the patent's worked example is 4,000 → 14 multiplications for a 4×1000 matrix (¶0044 in F2; F1 gives the same argument at FIG. 12–14); cells are one transistor so the "large dimension can be made very high for low cost"; masks for upper metal are "10–100× less" than full masks.

**Independent claim 1, verbatim** `[FACT]`:

> 1. A system comprising:
> a set of multipliers input-coupled to an input;
> a connectivity mesh;
> a set of readable cells wherein each readable cell in the set of readable cells is: (i) uniquely associated with a parameter of a vector, the parameter having a value; and (ii) coupled, via the connectivity mesh, to a multiplier, from the set of multipliers, that outputs a product of the value of the parameter and the input; and
> a read circuit that reads the product of the value of the parameter and the input from the set of readable cells.

**Most important dependent claims, verbatim** `[FACT]`:

> 4. The system of claim 3, wherein: the parameter is an n-bit value; and the set of multipliers has a cardinality of two to the n power.

> 12. The system of claim 1, wherein: each readable cell in the set of readable cells consists essentially of an access transistor.

> 13. The system of claim 1, further comprising: a parallel adder coupled to the read circuit that adds the product and a second product from the set of readable cells.

(Also material: claim 8 operational reconfigurability, claim 9 fabrication-time configurability, claim 10 mesh in metal layers, claim 11 independent word-line subsets, claim 14 accumulator, claim 15 two addresses + accumulate.)

**Family comparison** `[FACT]`: EP4792203A1, WO2025076622A1, CN122055698A and KR20260088579A carry **20 claims that are word-for-word identical** to the US set — no narrowing, no added subject matter. CA3307755A1 serves **bibliographic data only**; the Canadian A1 text was not available (see §10). Consequence: the scope of this family is uniform across jurisdictions, so a design-around must defeat the same element everywhere. The WO member is labelled *ceased* by Google — most likely because national-phase entry occurred; `[UNKNOWN]` whether that is a docketing artefact.

**What an engineer can reproduce from the disclosure alone** `[FACT]`-level: the whole digital datapath (16 multipliers, mesh, 1T array, sense amps, adder) for a small `B:C` matrix, because FIG. 3 and FIG. 12–14 give complete numeric walk-throughs.
**What is missing** `[UNKNOWN]`: the multiplier implementation (the patent offers "two operand input 4-bit floating point multipliers", "analog current or voltage", or "bit serial" and does not choose); the analog reference-level count and spacing; the sense-amp threshold and timing; how the mesh is laid out when `2^n` rails must cross a cell (it never gives a rail count per cell); the fan-out trimming algorithm; timing/clock rate; power.

---

### 3.2 F2 — US20250225198A1 · *Large parameter set computation accelerator using memory with parameter encoding*

**Bibliographic** `[FACT]`: App. US 19/014,806, filed 2025-01-09, priority US 63/619,662 (2024-01-10), published 2025-07-10, Pending, **24 claims**. Same three inventors. Family ID 96263940. Siblings WO2025147771A1, CN122514749A, TW202538509A — no EP, no KR.

**Problem stated** `[FACT]` (¶0001–0015): identical ML-cost framing as F1, plus the explicit statement of the alternative: "The system may also include a set of readable cells configured to store a set of **addresses** that is associated with a set of values of the set of parameters in an address space … a selection circuit configured to receive the set of multiplier outputs and the set of addresses … and produce an output using the set of multiplier outputs based on the set of addresses. In some embodiments, the selection circuit may include one or more multiplexers."

**Mechanism** (differs from F1 only in the selector):
1. Same `2^n` multiplier bank, same live `x`, same hardwired `v_i`. `[FACT]` ¶0050.
2. The array no longer stores *connections*; each cell stores an **`n`-bit address** identifying which multiplier output that weight corresponds to. `[FACT]` ¶0043: "the addresses are values 'a' to 'k' in readable cells 114, which are in a one-to-one correspondence with the numerical values '1' to '16'".
3. A read circuit reads a word line of addresses and applies them as **select inputs** to a bank of multiplexers whose data inputs are the `2^n` multiplier outputs. `[FACT]` claim 2; ¶0058: "selection circuit 110 may select four inputs at a time in response to receiving four addresses".
4. Output ordering follows address order, so the output vector is already in weight order. `[FACT]` claim 15.
5. Accumulate as before. `[FACT]` claim 17–19.

**Computational blocks** `[FACT]`: multiplier bank, **`n`-bit-wide ROM array** (not 1T-per-weight but `n` bits per weight), read circuit that drives mux selects, `C` multiplexers of `2^n`:1, deserializer, adder/accumulator, control.

**Memory type / cell** `[FACT]`: "the readable cells may be implemented in ROM, PROM, EEPROM, flash, cross-point memory, RAM, mask ROM, or any kind of memory. The readable cells may be registers, latches, or flip-flops" (¶0059). Cell = access transistor + programmed value (¶0061). So F2 explicitly permits a *writable* array — an important scope difference from F1.

**Electrical principles**: no analog physics required; purely digital select. Bit-serial variant passes one bit per cycle through the mux (FIG. 2, ¶0074); parallel variant passes all four bits (FIG. 3, ¶0076). The patent also notes that with 0 and 1 operands **no multiplier is needed at all** — pass-through and constant zero (¶0048: "two multipliers are not needed").

**Figures**: FIG. 1 block diagram (multipliers → mux → out, addresses from ROM); FIG. 2 two muxes fed by 16 bit-serial lines; FIG. 3 two muxes fed by 16 four-bit buses; FIG. 4A–4D the 1:4 × 4:4 worked example, with 4D showing four side tables in parallel into a parallel adder for a 4× speedup.

**Limitations** `[FACT]`: (i) the mux is in the signal path, so delay and area scale with `2^n` per output lane (¶0076 admits the parallel muxes are "more complex"); (ii) the array now stores `n` bits per weight, so it is `n×` denser in bits but `n×` larger than the 1T mesh cell; (iii) address decoding logic per lane is real logic, unlike F1's pure wiring.

**Advantages** `[FACT]`: no exotic metal mesh — works with an ordinary ROM/SRAM macro and a standard mux; re-programmable if the cells are writable; and the address indirection is the hook that F9 later generalises into a codebook.

**Independent claim 1, verbatim** `[FACT]` (method):

> 1. A method for accelerating computational operations comprising:
> multiplying, using a set of multiplier circuits, an input and a set of values associated with a set of parameters in a vector to produce a set of multiplier outputs; storing, in a set of readable cells, a set of addresses that is associated with the set of values of the set of parameters; reading, using a read circuit, the set of addresses stored in the set of readable cells for provision to a selection circuit; and selecting, using the selection circuit, an output from the set of multiplier outputs corresponding to the set of parameters of the vector based on the set of addresses.

**Independent claim 2, verbatim** `[FACT]` (system):

> 2. A system for accelerating computational operations comprising:
> a set of multiplier circuits configured to receive an input and generate a set of multiplier outputs based on multiplying the input with a set of values associated with a set of parameters in a vector; a set of readable cells configured to store a set of addresses that is associated with a set of values of the set of parameters in an address space; a read circuit configured to read the set of readable cells; and a selection circuit configured to receive the set of multiplier outputs and the set of addresses read by the read circuit, and produce an output using the set of multiplier outputs based on the set of addresses.

**Important dependents, verbatim** `[FACT]`:

> 20. The system of claim 2, wherein the selection circuit comprises one or more multiplexers.

> 15. The system of claim 2, wherein: the set of addresses is read by the read circuit in an order, and the output produced by the selection circuit comprises one or more of multiplier outputs selected from the set of multiplier outputs based on a correspondence with the set of addresses in that order.

> 6. The system of claim 2, wherein the set of multiplier circuits comprises multipliers with fixed inputs and programmable inputs or multipliers with programmable inputs.

**Family comparison** `[FACT]`: WO2025147771A1 carries the same 24 claims including the four configuration-method claims (21–24), which F1's family also has as 16–20 but with mesh language. CN122514749A (24 claims) and TW202538509A are translations. The absence of EP/KR in this family is notable given F1 has both.

**Reproducibility**: the digital mux variant is fully reproducible from FIG. 1–4 — one could build it in an FPGA. **Missing** `[UNKNOWN]`: mux transistor sizing, address ROM timing, how many addresses are read per cycle, and the mux depth question (a 16:1 single-stage mux at 4-bit width is 16×4 pass transistors per lane; the patent never says whether it is staged).

---

### 3.3 F3 — US12712039B2 · *Multibit high density read only memory using multiple reference biases* (the only granted patent)

**Bibliographic** `[FACT]`: App. US 18/776,254, filed 2024-07-18; priority US 63/527,825 (2023-07-20) **and** US 63/540,362 (2023-09-25); granted **2026-08-18** as US12712039B2; status Active; **31 claims**. Pre-grant publication US20250029669A1 (2025-01-23). Inventors Ljubisa Bajic, Lejla Bajic, Dragoljub Ignjatovic. Siblings: EP4732280A1, WO2025017539A1, CN121844381A, KR20260083288A, TW202526959A, CA3299111A1.

**Problem stated** `[FACT]` (¶0011–0013): mask ROM and PROM are dense but binary — "little else is needed besides a single storage element". The goal is to make **one transistor hold multiple bits** without a new process, so that "hundreds of gigabits of integrated ROM storage could be provided on an integrated circuit in close proximity to the computational elements", using "the same high speed logic transistors used for the computational elements".

**Mechanism, step by step:**
1. Generate `N+1` supply voltages `VDD_0 … VDD_N` from one input with a bank of **digital LDO regulators** `[FACT]` FIG. 4, ¶0058. Spacing "can be linear" and "can also be adjusted by a neural network that is designed to minimize noise".
2. For each cell, **mask-wire the drain** (and optionally the **gate**) to one of those rails. `[FACT]` claim 1: "connecting a first node of a transistor to a first supply voltage node … selected from a plurality of supply voltage nodes each biased by a respective voltage". Claim 15 adds the second terminal: "independently selected from among a first plurality … and … a second plurality".
3. The stored value is therefore a **connectivity state** (which rail) and, because the rail voltage sets the transistor's overdrive, also a **conductivity state** (`I_D` for a given read gate voltage). `[FACT]` claims 1 and 3.
4. A second, orthogonal axis: **fabrication flow**. Different threshold voltages by diffusion time/dose, "four fabrication flows that each differ by 100s of millivolts of threshold voltage" → `4·log2(N²)` bits `[FACT]` ¶0050. Different-`V_T` cells "occupy the same space in the memory array … and can be different only with regards to the chemical composition of the channel".
5. Read: assert word line (gate), let the bit-line capacitance charge through the cell, digitise. Three readout circuits are given:
   - **Comparator bank**: `N` comparators, each biased by the *same* regulator that defined a level, "in a one-to-one correspondence"; reference levels sit "approximately halfway between" adjacent cell levels. The highest comparator that trips is the value. `[FACT]` claims 6, 12; ¶0082, ¶0092–0094, FIG. 7.
   - **RC charge-time**: comparator + ring oscillator + counter; count until the bit-line cap reaches the reference. `[FACT]` claims 18, 21, 28–31; ¶0086–0089, FIG. 6.
   - **VCO**: bit line powers a VCO; count pulses in a fixed window. `[FACT]` claims 7–8, 13–14; ¶0096–0097, FIG. 8.
6. **Offset cancellation** is the elegant part: because the write rails and the comparator references come from the *same* regulators, "if a reference voltage for a storage element is lower than it was designed to be, the corresponding read circuit can have a threshold voltage for a comparator decreased accordingly" (`[FACT]` ¶0054, ¶0092).
7. Optional **neural decoder** on the read output, trained with an ATE supplying golden values (`[FACT]` claims 5, 11; ¶0099–0103, FIG. 9).

**Computational blocks**: LDO bank (N+1), word-line driver, bit-line pre-charge, `N` comparators or VCO+counter per bit line, decoder NN (optional), ATE interface + mux 911 for training, loss calculator.

**Memory type / cell**: 1T (FIG. 2, drain wired) or 2T (FIG. 3, separate read transistor 302 + storage transistor 306). Not a floating-gate device; a plain logic FET whose *bias* is programmed by metal.

**Electrical principles**: `[FACT]` — charge sharing to a rail voltage; `I_D ∝ (V_GS − V_T)²` in saturation as the physical basis of "conductivity state"; comparator threshold ladder; RC time constant; VCO frequency vs supply. `[FACT]` ¶0066 explicitly notes a failure mode: if the gate rail is below `V_T`, all drain-rail choices are **indistinguishable** — so the usable code space is not the full product of the two rails.

**Figures**: FIG. 1 prior-art 1T cell; FIG. 2 one-terminal programming with `VDD_1` selected by a dashed programmatic connection; FIG. 3 two-terminal (drain `VDD_1`, gate `VDD_0`); FIG. 4 LDO bank; FIG. 5 comparator pair with read references 505/506; FIG. 6 RC charge with counter; FIG. 7 regulator bank → comparator bank one-to-one; FIG. 8 VCO + counter; FIG. 9 array + denoising NN + ATE + golden values; FIG. 10/11 method flows.

Redrawn core (FIG. 7 principle):

```
   VDD_IN ──▶ [LDO_0]──V0 ─┬───────────────────────────────▶ cell drain (via programmed via)
            [LDO_1]──V1 ─┤
              ...         │        V0+V1/2, V1+V2/2, ... (midpoints)
            [LDO_N]──VN ─┴──▶ [cmp_1]…[cmp_N] ──▶ thermometer code ──▶ value
   bit line ─────────────────▶ (+) of all comparators
```

**Limitations** `[FACT]`: ¶0051 states the bit count "cannot be placed arbitrarily high and will depend on the characteristics of the storage elements and the sensitivity of the read circuits"; ¶0066 gives the gate-below-`V_T` degeneracy; the whole family is explicitly **noisy**, which is why F7 exists; read is analog so it is slower than a 1T digital ROM.

**Advantages** `[FACT]`: 1–4 bits per transistor, no special process, hundreds of Gbit on-die, "only consumes an appreciable amount of power when it is read" (¶0055), and bias-tracking cancels regulator drift.

**Independent claim 1, verbatim** `[FACT]` (granted):

> 1. A method comprising:
> providing a plurality of voltage regulators for generating a plurality of voltages for a multibit read only memory; and connecting a first node of a transistor to a first supply voltage node, wherein the first supply voltage node is selected from a plurality of supply voltage nodes each biased by a respective voltage in the plurality of voltages, wherein the transistor is in a multibit read only memory cell of the multibit read only memory, and wherein a value of the multibit read only memory cell is stored as a connectivity state of the transistor determined by the selected first supply voltage node.

**Independent claim 15, verbatim** `[FACT]` (the two-terminal version):

> 15. A method comprising:
> providing a plurality of voltage regulators for generating a plurality of voltages for a multibit read only memory; connecting a first node of a transistor to a first supply voltage node, wherein the first supply voltage node is independently selected from among a first plurality of supply voltage nodes biased by a respective voltage in the plurality of voltages, and wherein the transistor is in a multibit read only memory cell of the multibit read only memory; and connecting a second node of the transistor to a second supply voltage node, wherein the second supply voltage node is independently selected from among a second plurality of supply voltage nodes biased by a respective voltage in the plurality of voltages, wherein a value of the multibit read only memory cell is stored as a conductivity state of the transistor resulting from the independently selected first supply voltage node and the independently selected second supply voltage node.

**Important dependents** `[FACT]`:

> 5. The method of claim 4, further comprising: supplying the bit line voltage, as sensed by the read circuit, to a neural network, wherein the neural network has been trained on the multibit read only memory; and determining the value of the multibit read only memory using the neural network and the bit line voltage.

> 18. The method of claim 15, further comprising reading the multibit read only memory cell by: applying a read signal to a gate of a second transistor, wherein the second transistor is connected to: (i) a third node of the transistor; and (ii) a capacitor; charging the capacitor using a current that flows through the transistor and the second transistor; and sensing a charge time of the capacitor as it is charged by the current.

> 6. The method of claim 4, wherein: the read circuit comprises a set of comparators, and each comparator in the set of comparators has an input biased by a voltage regulator in the plurality of voltage regulators in a one-to-one correspondence.

**Family comparison — the one place where scope genuinely differs** `[FACT]`:
- **EP4732280A1 claim 1**: "…wherein the first supply voltage node is **biased by one of the voltages** in the plurality of voltages…" — it does **not** require that node to be *selected from a plurality of supply-voltage nodes*. The US granted claim 1 adds exactly that limitation ("selected from a plurality of supply voltage nodes each biased by a respective voltage"). So the **EP claim is broader** on the single-terminal embodiment.
- **EP claim 15** likewise says each node is "biased by one of the voltages", whereas **US claim 15** requires "independently selected from among a first plurality … and … a second plurality". Again EP is broader.
- Both sets have 31 claims, and the EP text otherwise tracks the US. Reading: the US examiner forced a narrowing that the EPO has not (yet) imposed; the EP was still pending with examination requested 2026-04-29.
- CA3299111A1: bibliographic only — priority 2023-07-20, filed 2024-07-19, published 2025-01-23, Pending.
- WO2025017539A1: 31 claims, wording matching EP (broader), which is normal for a PCT.

**Reproducibility**: high for the circuit (bias a FET's drain from a resistor ladder, compare with a ladder of comparators) — this could be breadboarded. **Missing** `[UNKNOWN]`: `N` (how many rails, hence bits/cell), the LDO accuracy needed, the guard band between levels, the read time, and the actual `V_T` engineering (`100s of mV` apart) that must coexist with the temperature coefficient. Also nothing on how many cells can share one LDO without IR drop.

---

### 3.4 F4 — US20260150278A1 · *Mask programmable ROM using shared connections*

**Bibliographic** `[FACT]`: App. US 19/178,504, filed 2025-04-14, priority US 63/634,451 (2024-04-15), published 2026-05-28, Pending, **21 claims**. Inventors Bajic, Bajic, Ignjatovic. Siblings WO2025217724A1, TW202606432A. Family ID 97402733.

**Problem** `[FACT]` (¶0013–0015, ¶0041): memory cost is ~70% of a computing architecture (DRAM ~50% of servers, SRAM ~50% of ML processor die); memory density improves only linearly with node while logic improves quadratically. The specific goal: a ROM whose **density is limited only by metal pitch**, with **no extra process steps**.

**Mechanism:**
1. One NMOS per cell. Source = **read line** (shared by a column, routed in metal-2 or above). Gate = **word line** (poly, shared by a row). Drain = **bit terminal**, deliberately enlarged.
2. **N bit lines are routed over the drain** in metal-1. Each bit line is either via-connected to the drain or not. `[FACT]` claim 1: "a first bit line routed over the bit terminal and not coupled to the bit terminal; and a second bit line routed over the bit terminal and coupled to the bit terminal to form a connection."
3. Programming = **one via mask**. `[FACT]` claim 7–8, ¶0053: "other process steps associated with the formation of the vias may still be conducted in all the potential locations".
4. **Value = which bit line(s) are connected.** Claim 4: "the connection represents a multi-bit value." `[FACT]` ¶0050: "if a transistor is connected to three bit lines, it may represent three different states"; with multivalue read, "the number of values … is the product of the number of bit lines … and the number of potential values per cell".
5. **Read**: pre-charge the read line; raise word line; activate *one* bit line (current sink pulling charge off, or current source pushing charge on); a sense amp detects the change. `[FACT]` claims 3, 15, 17–18, FIG. 4. Multiple bit lines are activated **sequentially** in successive cycles to extract all bits of one cell (¶0057, ¶0072: "four bits being read per cycle and 16 bits over the course of four cycles" for a 4-cell column).
6. **Leakage fix**: a **counter-doped contact** at the bit terminal forms a PN diode in series with each via. `[FACT]` claims 2, 6, 16; ¶0068–0071. NMOS: n-type bit terminal + strong P+ plug → diode reverse-biased when the bit line is low. PMOS: mirror image. Crucially, the P+ plug is formed by **the same implant as the substrate/well contact** (`[FACT]` ¶0071: "the P+ doped region 322 that forms the substrate contact of NMOS 302 may be formed by an implant process that is also used to form the P+ counter-doped contact region 316").

**Computational blocks**: address decoder, word-line driver, bit-line buffers (one per bit line, FIG. 2 items 272–278), pre-charge buffer per read line (248–254), sense amp per read line (256–262), output latch.

**Memory/cell structure**: `[FACT]` ¶0044 "the transistors that form the memory cells … can be the same types of transistors used for any other logic circuitry", ¶0041 metal pitch 24 nm (3 nm node) / 20 nm (2 nm node). FIG. 2 shows adjacent columns separated by a **dummy gate** and "source and drain regions of adjacent columns … placed in close proximity"; inter-row spacing "limited solely by the minimum allowed distance between the source and drain regions of adjacent transistors".

**Electrical principles**: `[FACT]` charge sharing into the bit-line capacitance; diode-clamped conduction; "the final voltage reached … or the time it takes for the voltage to change … may indicate the conductivity of the connection" (¶0061) — so an analog grade is available on top of the binary via pattern.

**Figures**: FIG. 1 five programmed cells on one transistor (vias 110b/c/d present, 110a absent); FIG. 2 8-transistor array with 4 bit lines per column, dummy gate 238, pre-charge 248–254, sense amps 256–262; FIG. 3 cross-section of NMOS and PMOS showing counter-doped diode; FIG. 4 read flow (pre-charge → word line → bit line → sense → output, repeat).

Redrawn (FIG. 2 topology):

```
        read line 240 ──┬──────────┬──────────┬──────────┬───  (metal-2, per column)
                        │          │          │          │
        ┌───────────────┴──┐  ┌────┴─────┐ ┌──┴───────┐ ┌┴─────────┐
 WL1 ───┤ g  NMOS 202      │  │ 204      │ │ 206      │ │ 208      │
        │  d──via──BL218   │  │ d  BL220 │ │ d  BL222 │ │ d  BL224 │
        └──────────────────┘  └──────────┘ └──────────┘ └──────────┘
                 ▲ BL buffers 272..278 (one per bit line, driven one at a time)
        ══════ dummy gate 238 ══════
 WL2 ───┤ 210 │ 212 │ 214 │ 216 │   (second row, shares BLs 228..234)
```
Sense amps 256–262 sit on the read lines, so **the number of simultaneously read values = number of read lines = number of columns**, and each cell yields `n_bl` bits over `n_bl` cycles.

**Limitations** `[FACT]`: (i) `n_bl` limited by metal pitch and by active-area size — "increased resistance in the active area can affect performance, and leakage current from the bit terminal to the transistor's body can become significant as the active area grows" (¶0052); (ii) `n_bl` read cycles per cell, so read bandwidth per cell is `1/n_bl`; (iii) binary unless combined with the F3 analog grading; (iv) still mask-programmed, so a new model = new via mask.

**Advantages** `[FACT]`: density set by metal pitch only; zero extra process steps (vias, dummy gates, well implant all reused); one mask to reprogram; explicitly aimed at "storing the model parameters that define machine learning models", with GPT-3 (175B) and GPT-4 (~1.76T) named (¶0045).

**Independent claim 1, verbatim** `[FACT]`:

> 1. A read only memory comprising:
> a transistor having a read terminal and a bit terminal, wherein the read terminal and the bit terminal are a source and a drain of the transistor; a word line coupled to a gate of the transistor; a first bit line routed over the bit terminal and not coupled to the bit terminal; and a second bit line routed over the bit terminal and coupled to the bit terminal to form a connection.

**Dependents** `[FACT]`:

> 2. The read only memory of claim 1, further comprising: a diode configured to couple the second bit line to the bit terminal.

> 4. The read only memory of claim 1, where the connection represents a multi-bit value.

> 11. The read only memory of claim 5, wherein a number of the plurality of bit lines that are routed over and coupled to the bit terminal is determined by an inter-wire distance between adjacent bit lines of the plurality of bit lines.

**Family**: WO2025217724A1 and TW202606432A only; no EP/KR/CN at time of reading `[FACT]`. That is a narrower geographic bet than F1–F3.

**Reproducibility**: very high — this is a standard via-programmed mask ROM plus a diode. **Missing** `[UNKNOWN]`: `n_bl` per cell in the real product (2? 4? 8?), the bit-line pitch actually used, sense-amp offset budget, and whether the diode is Schottky or PN in production (the spec says "may be", ¶0053).

---

### 3.5 F5 — US20250029671A1 · *Integrated random access memory using inverter loops*

**Bibliographic** `[FACT]`: App. US 18/769,849, filed 2024-07-11, priority US 63/527,825 (2023-07-20) and US 63/546,920 (2023-11-01), published 2025-01-23, Pending, **20 claims**. Inventors Bajic (sole). Siblings EP4732279A1, WO2025017481A1, CN121889853A, KR20260084591A, TW202507721A, CA3299101A1.

**Problem** `[FACT]` (¶0011–0012): memory is ~70% of system cost; SRAM cell scaling gives only linear density benefit while logic gives quadratic; "the lack of any architectural progress in random access memory for 60 years". Goal: a RAM cell made of **ordinary logic inverters**, smaller than an SRAM cell (6T), integrated into logic without a separate memory region.

**Mechanism:**
1. A cell is a **ring of an odd number of inverters** (FIG. 1 shows nine; ¶0071 suggests 3 or 5 for lower power). `[FACT]` claim 5, ¶0049.
2. The value is an **oscillation state** — not a voltage level. Three encodings are disclosed:
   - **DOGRAM** — a pattern/line-code of pulses circulating; value = the pattern (¶0058–0060, FIG. 5: RZ and NRZ waveforms with 4 intervals ⇒ 4 bits).
   - **Pulse count** in an interval, counted by a counter (¶0106–0112, FIG. 6).
   - **OPRAM** — a **pulse width**; width maps monotonically to an analog value (¶0101–0103, FIG. 7: width 723→33, width 727→74).
3. **Write**: break the loop with an inverting multiplexer in series (FIG. 5 control circuit 501), flush all nodes to a constant for at least one loop period, inject the pattern by toggling a node, then close the loop. `[FACT]` claim 6, ¶0070, ¶0100.
4. **Read**: high-impedance tap on a signal node; a counter with a fast oscillator, or a toggle flip-flop, or a CDR circuit sampling at fixed intervals; or **multiple taps read in parallel** to shorten latency (¶0067, FIG. 4 with sensors 421–429). `[FACT]` claims 7–11.
5. **Power**: run the ring at `V_DD ≤ V_Tn + V_Tp` — the worked example is 250 mV + 200 mV ⇒ 450 mV supply, versus >1 V for logic (¶0074–0075). `[FACT]` claim 13.
6. Optional **encoder/decoder neural networks** in the write and read paths (¶0021, ¶0077, FIG. 8). `[FACT]` claim 14.

**Computational blocks**: ring cell, write control (inverting mux / pull devices), sense tap, counter + oscillator, CDR/latch for pattern read, address decoder, optional NN.

**Memory type**: dynamic in the physical sense — the value is a travelling wave, so it must keep oscillating; it is **not** refreshed from an external line but it does consume switching energy continuously. `[HYPOTHESIS]` that is the central risk of this family: a 450 mV ring still burns `C·V²·f` forever, so a large array at high frequency may lose to SRAM on energy; the patent's mitigation is to minimise edges per bit and use long loop periods (¶0060, ¶0071).

**Electrical principles** `[FACT]`: ring-oscillator loop time set by inverter rise/fall and thresholds (¶0049); **odd** inverter count so rise/fall asymmetry cancels every second lap instead of compounding (¶0053); sub-threshold operation; pulse-width modulation as analog storage.

**Figures**: FIG. 1 nine-inverter loop with read 120 / write 121; FIG. 2 continuous sensor; FIG. 3 sampled sensor; FIG. 4 nine sensors on nine nodes; FIG. 5 inverting mux + RZ/NRZ states and a 4-interval (4-bit) example; FIG. 6 pulse counting with four waveform variants; FIG. 7 pulse-width with preamble/postamble; FIG. 8 encoder/decoder NN with loss feedback.

**Limitations** `[FACT]`: (i) needs a minimum read window ≥ one loop period (or several taps); (ii) write is a multi-phase sequence (flush + inject + close), slower than an SRAM write; (iii) analog pulse-width storage is noise-sensitive, hence the NN; (iv) the cell is dynamic, so a stalled clock loses data unless the ring keeps running — `[HYPOTHESIS]` this makes it unsuitable for a power-gated consumer part without an explicit refresh/keep-alive scheme.

**Advantages** `[FACT]`: cell built from minimum-size logic FETs, same process flow as logic (claim 2), potentially denser than 6T SRAM, multi-bit per cell, low supply, and mixable with logic ("blocks of RAM transistors could be mixed in with blocks of computational logic transistors") — the last point is architecturally important because it removes the memory/logic area split.

**Independent claim 1, verbatim** `[FACT]`:

> 1. A random access memory comprising:
> a set of loops of inverters, wherein the loops of inverters in the set of loops of inverters are addressable using a set of corresponding addresses; a write circuit configured to write a value to a first loop of inverters when provided with a corresponding address for the first loop of inverters, wherein the first loop of inverters is in the set of loops of inverters and the corresponding address is in the set of corresponding addresses; and a read circuit configured to read the value from the first loop of inverters when provided with the corresponding address.

**Dependents** `[FACT]`:

> 6. The random access memory of claim 1, wherein: the write circuit is configured to write the value to the first loop of inverters by forcing the first loop of inverters into an oscillation state; and the read circuit is configured to read the value from the first loop of inverters by detecting the oscillation state of the first loop of inverters.

> 13. The random access memory of claim 1, further comprising: a memory array voltage regulator that provides a memory supply voltage to the loops of inverters in the set of loops of inverters; and a pair of transistors that form part of an inverter in the loops of inverters, wherein the pair of transistors have a pair of threshold voltage; wherein the memory supply voltage is equal to or less than a sum of the pair of threshold voltages.

> 14. The random access memory of claim 1, further comprising: an encoding neural network that forms part of the write circuit; and a decoding neural network that forms part of the read circuit.

**Family**: EP4732279A1 text confirmed identical; 20 claims. CA3299101A1 bibliographic only.

**Reproducibility**: high for a single cell (3-inverter ring + counter); **low for an array** — nothing on sense sharing, address decoding for a ring, or how many rings can share one counter. **Missing** `[UNKNOWN]`: loop period in a real process, jitter/ phase noise, retention vs. power-gating, and the actual cell area vs. 6T SRAM (the patent asserts smaller, gives no number).

---

### 3.6 F6 — US20250238726A1 · *Computing architecture with model core and fine-tuning portion*

**Bibliographic** `[FACT]`: App. US 18/986,431, filed 2024-12-18, priority US 63/613,041 (2023-12-20), published 2025-07-24, Pending, **22 claims**. Three inventors. Siblings WO2025129343A1, CN122397025A, TW202536716A, KR20260127431A.

**Problem** `[FACT]` (¶0013, ¶0035–0036): large models have hundreds of billions of parameters; training costs millions; a mask-ROM accelerator is cheap per unit but frozen, so it cannot serve many customers. PEFT/LoRA "allows for the targeted modification of a large ML model for a specific application without having to retrain all the parameters" — the patent's own example is adapting a general chat GPT into a Chinese→English translator.

**Mechanism:**
1. Split the parameter store in two by **when it is fixed**: `model core 101` fixed at **fabrication** (mask ROM) and `fine-tuning portion 102` fixed later — at final test, at deployment, or by the user. `[FACT]` claims 1–4, ¶0038–0039, ¶0047–0051.
2. The core is denser; the FT portion is less dense but writable. `[FACT]` claim 4: "the first memory has a higher density than the second memory"; claim 3 lists SRAM/DRAM/other programmable ROM for the second.
3. At inference the engine consumes **both**. Three wiring options (FIG. 2): (a) **parallel adapter** — input feeds both the frozen weight matrix and a low-rank adapter, outputs summed; (b) **low-rank replacement** — the adapter replaces the layer; (c) **parameter replacement** — individual core parameters are overridden. `[FACT]` ¶0053, ¶0061–0063, claims 9–10.
4. Overriding is done by an **address table**, because ROM cannot be erased: "modifying an address table used to access the model parameters 103 with addresses for replacement parameters 104" (`[FACT]` ¶0058, ¶0054).
5. A **status register** selects original vs. one of several fine-tuned versions. `[FACT]` claim 22, ¶0059.
6. Two distribution flows: ship the core and let the customer fine-tune (keeps training data local), or fine-tune at the factory per order (keeps an inventory of one core design). `[FACT]` ¶0066–0068.

**Computational blocks**: mask-ROM core, writable FT memory, address/indirection table, adapter arithmetic (two small matmuls + add), status register, inference engine.

**Memory types**: first = mask ROM (also OTP/PROM/EPROM/EEPROM per ¶0047); second = SRAM, DRAM, EPROM, flash, EEPROM.

**Electrical principles**: none analog. This is an architecture/organisation patent. Its novelty is the *split by fixity*, not any circuit.

**Limitations admitted** `[FACT]`: the replaced core parameters become dead weight — "these superfluous parameters represent wasted memory consumption of the model core. However, given the significant disparity between the space and power consumption of less configurable circuitry, the resources … are relatively minor" (¶0040). Also: running the PEFT routine on-chip "will likely be more efficient to run the routines externally" (¶0056).

**Advantages** `[FACT]`: one mask set serves many customers; the cheap part is huge and the expensive part is small; the customer's training data never leaves the customer.

**Independent claim 1, verbatim** `[FACT]` (note the original typo "fined-tuned"):

> 1. A computing architecture comprising:
> a hard-wired model core configured to store a set of parameters of a machine learning (ML) model; and a programmed fine-tuning portion configured to store a set of fine-tuning parameters for a fined-tuned ML model, wherein the fine-tuned ML model is a fine-tuned version of the ML model.

**Independent claim 6, verbatim** `[FACT]`:

> 6. A computing architecture comprising:
> a model core configured to store a set of parameters of a machine learning (ML) model in a first memory; a programmed fine-tuning portion configured to store a set of fine-tuning parameters for a fine-tuned ML model in a second memory, wherein the fine-tuned ML model is a fine-tuned version of the ML model, and the first memory has a higher density than the second memory; and an inference engine configured to use the set of fine-tuning parameters for the ML model to generate an inference from the fine-tuned ML model.

**Dependents** `[FACT]`:

> 9. The computing architecture of claim 6, wherein the set of fine-tuning parameters forms a low rank adaptation adapter for the ML model.

> 10. The computing architecture of claim 6, wherein the set of fine-tuning parameters replaces a corresponding set of parameters of the ML model in the fine-tuned ML model.

> 22. The method of claim 19, wherein a status register is configured to determine a version of the fine-tuned ML model used to generate an inference.

**Family**: KR20260127431A is a straight translation (22 claims, claim 1 identical). WO2025129343A1 22 claims.

**Reproducibility**: trivially reproducible as a *system* (mask ROM + SRAM + override table). **Missing** `[UNKNOWN]`: sizes, the adapter's rank, where the adapter arithmetic is executed (the patent says "fine-tuning portion can include logic" but never specifies a datapath), and how the override table is kept coherent with the mesh (in F1 the "address" is physical wiring, so an override must either bypass a cell or add a second read port — not addressed).

---

### 3.7 F7 — US20250028935A1 · *Integrated denoising neural network for high density memory*

**Bibliographic** `[FACT]`: App. US 18/775,368, filed 2024-07-17, priority US 63/527,825 (2023-07-20), published 2025-01-23, Pending, **24 claims**. Inventor Bajic (sole). Siblings EP4732191A1, WO2025017536A1, CN121844320A, KR20260076190A, TW202509929A, CA3299108A1.

**Problem** `[FACT]` (¶0036): high-density multivalue memories have noise from "defects in individual storage elements, crosstalk between storage elements in an array, noise during a read operation … and noise during a write operation", and these are "particularly severe in high-density memories and memories having multi-value storage elements".

**Mechanism — and the counter-intuitive core:**
1. Put a **learned encoder** before the write circuit and a **learned decoder** after the read circuit. `[FACT]` claim 1.
2. The encoder **increases** dimensionality; the decoder **decreases** it back. `[FACT]` claim 2: "the encoder neural network increases a dimensionality of the write values … the decoder neural network decreases a dimensionality of the read values … the dimensionality of the write values is equal to a dimensionality of the decoded read values."
3. The expansion factor must be **smaller than the bits per cell** — 1.5× with 3-bit cells — so redundancy costs less than the density gained. `[FACT]` claim 3, ¶0125–0128: "since 3-bit storage elements are used, the number of storage elements required is reduced despite the use of the encoder".
4. The extra latent dimensions "may store derived aspects … including averages, statistical moments, and relationships between values" (¶0117).
5. Encoder + noise source + decoder can be a **variational autoencoder**, with the memory noise itself providing the latent fluctuation needed for training. `[FACT]` claim 9, ¶0120.
6. Training: loss calculator compares decoded output to a training output; backprop adjusts decoder weights; a **gradient-flow connection** carries gradients to the encoder. `[FACT]` claims 4–6.
7. Encoder weights live in **single-value ROM** on the same substrate, sized **<10% of the multivalue array** — deliberately noise-free, so the denoiser does not itself need denoising. `[FACT]` claim 7, ¶0048.
8. Why it works at all: with multivalue analog storage "the reference range is split into smaller segments such that neural networks have a better chance at correcting to the ground truth values", whereas a binary cell fails when noise pushes the value across the single midpoint. `[FACT]` ¶0128–0130.

**Computational blocks**: encoder NN, write circuit, multivalue array, read circuit, decoder NN, loss calculator, gradient path, ROM for NN weights, mux to switch between training and normal input.

**Memory types**: multivalue ROM or RAM; the RAM version is the inverter-loop array of F5 (`[FACT]` claims 10–11), and the ROM version is the F3 bias-programmed cell. FIG. 3/FIG. 4 of the Korean sibling confirm both variants exist.

**Electrical principles**: none new; the novelty is entirely the statistical/coding layer. `[HYPOTHESIS]` the real function is a learned **non-uniform quantiser plus soft-decision decoder** — it re-maps the codebook so that levels which are physically far apart in `I_D` carry more information, and it uses inter-cell correlation (crosstalk) as side information rather than fighting it.

**Limitations** `[FACT]`: the encoder costs extra cells (`1.5/3` overhead is the claimed sweet spot, and it only pays if the cell holds ≥3 bits — at 2 bits the 1.5× expansion is a net loss, which the claim-3 inequality encodes); the NNs need training per design and optionally per part (¶0046 of the EP sibling mentions LoRA-style per-part fine-tuning); the decoder adds latency on every read.

**Advantages** `[FACT]`: relaxes the analog design constraints — "design constraints imposed on the memory may be relaxed so that the memory can be designed to be denser, have lower power, or be faster while maintaining the same performance" (¶0019); and it enables **less regular layouts**, letting memory follow logic contours (¶0103 of F3: "the layout of ROM memory array 903 to be more conformal to the required layout of the processing circuitry").

**Independent claim 1, verbatim** `[FACT]`:

> 1. A memory comprising:
> an array of storage elements, wherein each storage element in the array of storage elements is a multi-value storage element; an encoder neural network configured to receive write values for storage in the storage elements of the array and encode the write values into encoded write values; a write circuit configured to write the encoded write values in the storage elements in the array as stored values; a read circuit configured to read the stored values from the storage elements in the array; and a decoder neural network configured to receive read values from the read circuit and decode the read values into decoded read values.

**Dependents** `[FACT]`:

> 2. The memory of claim 1, wherein: the encoder neural network increases a dimensionality of the write values when encoding them into the encoded write values; the decoder neural network decreases a dimensionality of the read values when decoding them into the decoded read values; and the dimensionality of the write values is equal to a dimensionality of the decoded read values.

> 3. The memory of claim 2, wherein: a factor by which the encoder neural network increases the dimensionality of the write values is less than a number of bits that can be stored in each of the storage elements.

> 12. A memory comprising: an array of storage elements storing stored values, wherein each storage element in the array of storage elements is a multi-value read only storage element; a read circuit configured to read the stored values from the storage elements in the array as read values; and a decoder neural network configured to receive the read values from the read circuit and decode the read values into decoded read values; wherein the decoder neural network decreases a dimensionality of the read values when decoding them into the decoded read values.

**Family**: KR20260076190A confirmed as a translation with 24 claims including the 1.5×/3-bit example; EP4732191A1 description matched, claims not present in the fetched text `[UNKNOWN]`; CA3299108A1 bibliographic only.

**Reproducibility**: the *training loop* is reproducible in simulation today. **Missing** `[UNKNOWN]`: encoder/decoder topology (layer count, width), training-set size, whether the encoder is fixed at design time or per part, and the accuracy actually recovered. The single most important missing number in the whole portfolio is **how many dB of noise this buys**.

---

### 3.8 F8 — WO2026044403A1 · *Integrated circuit with fine tuning model parameters for noisy memory cancellation*

**Bibliographic** `[FACT]`: PCT/CA2025/051112, filed 2025-08-25, priority US 63/686,732 (2024-08-24), published 2026-03-05, Pending, 23 claims (US sibling). Attorney docket **TAAL-012**. Siblings US20260057301A1 (published 2026-02-26, 23 claims), TW202618615A. EP designated 2026-04-15.

**Problem** `[FACT]` (¶0005–0008): dense memories are noisy; noise corrupts the write, the retention, or the read; and the effect is *chip-specific*. A model that is accurate on a clean machine degrades on this one.

**Mechanism — the inversion that matters:**
1. Train the model on a big system, then **add it to the target chip** and store it in the dense memory. `[FACT]` claim 1.
2. **Fine-tune the model on that chip, against that chip's memory**, to "counteract performance degradation … attributable to the first memory set". The ROM is **not modified** (claim 4: "training … without modifying the machine learning model stored in the first memory set"). `[FACT]` claim 1, 4.
3. The product of fine-tuning is a set of **fine-tuning parameters** — a LoRA/PEFT adapter (claim 5) or a set of replacement parameters (claim 6) — stored in a second, less dense, less noisy memory (claim 7–10).
4. Training runs **on the chip**, in hardware, using the same inference engine that will later serve tokens. `[FACT]` claim 12, ¶0039: "the automated training routine can use the same inference engine that is subsequently used by the computing architecture to generate inferences".
5. Training repeats the same labelled examples many times "in order to characterize and correct for memory noise statistics (e.g., to train for the mean and standard deviation of the noise sources … when the parameters are time variant values)" (¶0037). The loss accepts multiple outputs as a batch (claim 13).
6. The routine is **opaque** to the user — no user input, no designer input (¶0040).
7. Same ASIC serves many models: change the mask ROM content, and each part self-calibrates (¶0009).

**Computational blocks**: mask-ROM model core, writable FT memory, inference engine, **on-chip training loop** (forward, loss, backward for the adapter only), training-data source, status register.

**Memory types**: first = mask ROM; second = EPROM/flash/SRAM/DRAM. The patent also contemplates storing FT params in the *same* memory (claim 11). Dimensional anchor: "more than 5 terabits per square inch" (¶0036).

**Electrical principles**: none. This is a *process* patent — and it is the only patent in the portfolio whose independent claim is a method of using a chip rather than a circuit.

**Limitations admitted** `[FACT]`: the amount of fine-tuning must be small or the economics collapse — the spec asserts the FT set is "between 10^6 and 10^9 times smaller than the number of … original model parameters" (¶0038). **This number is internally inconsistent with the LoRA arithmetic**: a rank-16 LoRA on all projections of an 8B model is ~0.29e8 parameters, i.e. ~270× smaller, not 10^6×. Either the spec means something else (e.g. only a subset of layers), or it is an error. Flagged in §9.

**Advantages** `[FACT]`: no loss of accuracy from noisy storage; no need to ship training data off-chip; per-part calibration; "modest systems … can be used to store extremely large machine learning models and generate accurate inferences therefrom without a network connection" (¶0006).

**Independent claim 1, verbatim** `[FACT]`:

> 1. A method comprising:
> adding a machine learning model to a computing architecture, wherein the machine learning model is trained on the computing architecture after being added to the computing architecture, and wherein the machine learning model is stored in a first memory set on the computing architecture; and fine-tuning the machine learning model to counteract performance degradation of the machine learning model on the computing architecture that is attributable to the first memory set.

**Independent claim 14, verbatim** `[FACT]`:

> 14. A computing architecture comprising: a hard-wired model core configured to store a machine learning model; and a programmed fine-tuning portion configured to store a set of fine-tuning parameters, wherein:
> (i) the programmed fine-tuning portion stores a set of fine-tuning parameters for a fine-tuned machine learning model,
> (ii) the fine-tuned machine learning model is a fine-tuned version of the machine learning model, and
> (iii) the fine-tuning portion counteracts performance degradation of the machine learning model on the computing architecture that is attributable to the hard-wired model core.

**Dependents** `[FACT]`:

> 3. The method of claim 1, wherein: the first memory set includes a multibit memory having a set of cells, each cell of the multibit memory stores a multibit value, and the performance degradation … is attributable to a set of noise sources in the first memory set.

> 12. The method of claim 1, further comprising: running an automated training routine for the fine-tuning of the machine learning model, wherein the automated training routine is instantiated in hardware on the computing architecture.

> 17. A computing architecture comprising: a first memory set configured to store a machine learning model with a set of parameters; a second memory set configured to store a set of fine-tuning parameters for a fine-tuned machine learning model, wherein the fine-tuned machine learning model is a fine-tuned version of the machine learning model that has been fine-tuned to counteract performance degradation … attributable to the first memory set; and an inference engine configured to generate an inference from the fine-tuned machine learning model using the set of fine-tuning parameters.

**Figures** (F8-FIG. 4/5/6 are the important ones): FIG. 4 the F3 charge-sharing ROM cell in context — "the on-resistance and threshold voltages of the read transistor … do not contribute to the voltage to which the capacitor (i.e., the bit line) is charged … As such, the variances in those values … do not need to be learned by neural networks" (¶0070); FIG. 5 the inverter-loop RAM cell; FIG. 6 a **multibit DRAM cell** (1T1C with `V_C0, V_C1, V_C2` charge levels).

**Note on FIG. 4 vs FIG. 9 of F3** `[FACT]`: F8 argues that the *charge-sharing* cell (F3's FIG. 2 embodiment) is inherently cleaner than the *conductivity* cell (F3's FIG. 3), because the bit line settles at the applied rail and the transistor's own `V_T`/`R_on` drop out. That is a real design preference expressed in the later filing, and it narrows which F3 embodiment Taalas actually prefers.

**Family**: US20260057301A1 (23 claims, same), TW202618615A. No CN/KR/EP publication yet; EP designating-in was recorded 2026-04-15.

**Reproducibility**: the *method* is reproducible today on any GPU (train a LoRA against a simulated noisy quantiser). **Missing** `[UNKNOWN]`: how many tokens/steps, what the loss is, how the noise model is measured on-die, and whether the fine-tune runs at manufacture or in the field.

---

### 3.9 F9 — US20260023566A1 · *Hardware implemented codebook pointers*

**Bibliographic** `[FACT]`: App. US 19/274,284, filed 2025-07-18, priority US 63/673,669 (2024-07-19), published 2026-01-22, Pending, **20 claims**. Inventor Bajic (sole). Siblings WO2026015986A1, TW202605592A.

**Problem** `[FACT]` (¶0015–0017): a model needs both storage and *efficient manipulation*; "compression techniques … introduce trade-offs such as potential loss of precision and increased computational overhead". The specific pain: changing quantization or dtype normally means rewriting the whole model.

**Mechanism:**
1. A **small register file** holds "all the potential values the variables … may take" — i.e. the *distinct* values, at most `2^n` of them. `[FACT]` ¶0045, ¶0056.
2. The **large array** holds not values but **indices/addresses** into that register file. `[FACT]` claim 1, ¶0052: "the readable cells do not store the actual values … but store pointers or addresses that indirectly reference the values stored in a separate set of registers".
3. Read: address from the cell → control input of a **multiplexer** whose data inputs are the registers → output is the value. `[FACT]` claims 1, 5, ¶0063.
4. Two physical implementations are claimed as alternatives: **stored addresses + mux** (claim 1) and **a connectivity mesh from registers to cells** (claim 6). `[FACT]` claim 6, ¶0074–0078.
5. **The payoff**: rewrite 16 registers and the whole model is re-quantised — "the number of required modification operations decreases from 4,000 … to 16" (¶0072). Change uniform→biased quantization, 4-bit→8-bit, float→int, all without touching the array. `[FACT]` claims 15–18.
6. Even the *mapping* can be changed without changing registers, via "configurable translation logic" or an **auxiliary connectivity mesh** (one-time-programmable primary + electrically reprogrammable auxiliary). `[FACT]` ¶0047–0048.
7. Registers can be evaluated by K-means over the actual weight distribution, placing fine quanta where weights cluster. `[FACT]` ¶0097.

**Computational blocks**: register file (`2^n` entries, `m` bits wide), address array (`n` bits per weight), read circuit, `C` multiplexers (or mesh), optional translation logic / auxiliary mesh, controller.

**Memory types**: readable cells may be ROM/PROM/EEPROM/flash/cross-point/RAM/SRAM/MRAM/mask ROM/register/latch/flip-flop (¶0057); registers are explicit storage.

**Electrical principles**: none required — pure indirection. With the mesh variant, the same charge-sharing read as F1.

**Figures**: FIG. 1 registers 102 (16 values) → mux 110 ← addresses a–p from array 114; FIG. 2 same but mesh 204 replaces the mux, cells carry *connectivity states* a–p; FIG. 3 the money figure — identical pointers, 4-bit integer values `[9,11,13,10]` vs 8-bit float values `[8.25, 8.75, 10, 8.5]`; FIG. 4 flow.

Redrawn FIG. 3 logic:

```
        same 20 hardware pointers (a…t), fixed in ROM/metal
                 │
   registers  ───┴──▶ 4-bit even quanta:  {…,9,  11,   13,  10,   …}
   (rewritable)       8-bit biased:       {…,8.25,8.75,10.0,8.5, …}
                 └──▶ identical cell addresses, different numbers
```

**Limitations** `[FACT]`: every read pays a mux/register access, so the register file and its fan-out is on the critical path; only `2^n` distinct values are representable, so extreme outliers are clipped (the patent's answer is biased quantization, ¶0096); and the array must hold `n` bits per weight, i.e. it is not the 1T-per-weight mesh.

**Advantages** `[FACT]`: model-wide re-quantisation at constant area; dtype change without re-spin; the same trick makes a *noisy* memory usable, because the codebook can be chosen to maximise the distance between levels that are physically distinguishable — which links F9 directly to F7/F8.

**Independent claim 1, verbatim** `[FACT]`:

> 1. A system comprising:
> a set of registers storing a set of values; a set of readable cells storing a set of addresses; a read circuit that is read-coupled to the set of readable cells; and a selection circuit that is input-coupled to the set of registers, control-coupled to the read circuit, and configured to provide a set of outputs using the set of values from the set of registers based on the set of addresses read from the read circuit.

**Independent claim 6, verbatim** `[FACT]`:

> 6. A system comprising:
> a set of registers storing a set of values; a set of readable cells; a configurable connectivity mesh coupling the set of registers to the set of readable cells; a read circuit that is read-coupled to the set of readable cells and configured to provide a set of outputs using the set of values as provided from the set of registers to the set of readable cells via the configurable connectivity mesh.

**Dependents** `[FACT]`:

> 15. The method of claim 14, further comprising modifying the set of values in the set of registers to alter a quantization for the set of variables.

> 19. The method of claim 14, wherein the set of variables in the data structure is modified based on a modification of the set of values in the set of registers without changing an addressing scheme or a connectivity infrastructure.

**Family**: WO2026015986A1, TW202605592A; no EP/CN/KR.

**Reproducibility**: fully reproducible (a lookup table + registers). **Missing** `[UNKNOWN]`: register width, how the registers are written at runtime without a bus, and whether the register file is duplicated per macro (which it must be, for fan-out).

---

### 3.10 Bibliographic-only members

`[FACT]` The following returned a Google page with `<section itemprop="application">` present but **no description and no claims** — Canadian applications published without an OCR'd body. They are recorded here for completeness and their content is taken to match their US siblings, which is an assumption, not a reading:

| Number | Title | Priority | Filed | Published | Status |
|---|---|---|---|---|---|
| CA3307755A1 | Configurable connectivity mesh | 2023-10-11 | 2024-10-11 | 2025-04-17 | Pending |
| CA3299111A1 | Multibit ROM / multiple reference biases | 2023-07-20 | 2024-07-19 | 2025-01-23 | Pending |
| CA3299101A1 | Integrated RAM using inverter loops | 2023-07-20 | 2024-07-16 | 2025-01-23 | Pending |
| CA3299108A1 | Integrated denoising NN for high density memory | 2023-07-20 | 2024-07-19 | 2025-01-23 | Pending |

`[UNKNOWN]` Canadian claim scope. Canadian practice permits broader functional language than US §112, so a CA sibling is a plausible source of *broader* claims than the US — worth a CIPO file-wrapper check (see §8).

---

## 4. Cross-patent mechanism comparison

| Dimension | F1 mesh (US…3802) | F2 address (US…5198) | F3 analog ROM (US12712039) | F4 via ROM (US…0278) | F5 inverter RAM | F9 codebook |
|---|---|---|---|---|---|---|
| What the cell stores | *nothing* — a connection to a metal rail | `n`-bit index | a **bias** (which rail) ⇒ conductance | a **via pattern** | an oscillation state | `n`-bit index |
| Devices per weight | 1 transistor | 1 transistor + `n` bits of ROM | 1 or 2 transistors | 1 transistor | 3–9 inverters | 1 transistor + `n` bits |
| Where the weight "is" | metal/via layer | ROM bits | metal/via + analog bias | metal/via | oscillating charge | ROM bits |
| Bits per cell | 1 **value**, `log2(V)` bits of info | `n` | 1–4 (claim-limited) | 1..`n_bl` | 1–4 | `n` (as index) |
| Selector | mesh (wires) | mux (`2^n`:1) | none — analog level | bit-line buffers | address decoder | mux or mesh |
| Readout | charge share → SA | digital mux → bus | comparator ladder / RC time / VCO | charge share → SA | counter / CDR / timer | mux → bus |
| Analog? | optional | no | **yes** | no (graded possible) | **yes** (pulse width) | no |
| Writable? | no (mask) | optional | no (mask) | no (mask) | **yes** | index no, values yes |
| Needs denoiser? | no | no | **yes** | no | **yes** | helps |
| Main cost | `2^n` rails per cell | `2^n`:1 mux per lane | LDO bank + `N` comparators | `n_bl` read cycles | refresh energy | register fan-out |
| Patent status | pending (6 jurisdictions) | pending (4) | **granted 2026-08-18** | pending (3) | pending (6) | pending (3) |

**Reading of the table** `[HYPOTHESIS]`: F1/F2/F4 are one product line (digital, exact, HC1/HC2). F3/F5/F7/F8 are a second, later product line (analog, dense, self-calibrating). F6/F9 are the commercial wrapper that makes either line sellable per customer. The 2023-07-20 priority cluster is the analog line; the 2023-10-11 cluster is the digital line. Whoever wrote the portfolio was hedging between "exact but 138–276 mm² of metal" and "dense but noisy and needing a neural network".

---

## 5. Reconstructed architecture

This section is the deliverable's centre of gravity. Each block is tagged with its evidence class. Where a block is `(B)`, the inference chain is written out explicitly.

### 5.1 Evidence classes used

- **(A)** literally described in a patent (cite).
- **(B)** follows from combining ≥2 patents; chain shown.
- **(C)** my engineering hypothesis; falsifier stated.

### 5.2 Block diagram

```mermaid
flowchart TB
  subgraph HOST["Host / PCIe (not in patents)"]
    PCIE[PCIe endpoint + DMA]
    DDR[(External DRAM<br/>weights overflow, KV,<br/>adapter store)]
  end

  subgraph CHIP["Taalas-style die (one reticle, ~815 mm²)"]
    direction TB
    CTRL["Control sequencer<br/>layer/graph schedule<br/>word-line + address generation<br/>(A: F1 cl.15, F2 cl.18)"]

    subgraph CORE["Model Core — mask-ROM plane (A: F4 cell, F1 mesh)"]
      MESH["Connectivity mesh<br/>2^b rails over each cell<br/>(A: F1 cl.1/8/9/10)"]
      ROMARR["1T cell array<br/>1 transistor per weight<br/>value = which rail the drain via-hits<br/>(A: F1 cl.12, F4 cl.1)"]
      WL["Word-line drivers<br/>+ address decoder<br/>(A: F1 cl.11)"]
      PRE["Pre-charge / bit-line buffers<br/>(A: F4 cl.3, F1 FIG.6)"]
      SA["Sense amplifiers<br/>(A: F1 cl.1 'read circuit')"]
    end

    subgraph MUL["Multiplier bank (A: F1 cl.1/4)"]
      M0["× v0"]
      M1["× v1"]
      MD["… × v(2^b−1)"]
      SER["Serializer / trimmed driver<br/>(A: F1 ¶0046)"]
    end

    subgraph ACC["Readout & reduce"]
      DES["Deserializer<br/>(A: F1 cl.5)"]
      ADD["Parallel adder / accumulator<br/>(A: F1 cl.13/14)"]
      ACT["Activation SRAM<br/>(B: F1 needs x; F2 ¶0069)"]
    end

    subgraph FT["Fine-tuning portion (A: F6 cl.1/6, F8 cl.14)"]
      LOSRAM["Writable adapter memory<br/>LoRA A/B matrices<br/>(A: F6 cl.9, F8 cl.5)"]
      LOLOGIC["Adapter matmul + add<br/>(C: F6 ¶0061 says 'logic', no datapath given)"]
      OVR["Address override table<br/>(A: F6 ¶0054/0058)"]
    end

    subgraph CODEC["Optional: analog line only"]
      ENC["Encoder NN (write)<br/>(A: F7 cl.1/2)"]
      DEC["Decoder NN (read)<br/>(A: F7 cl.1/2, F3 cl.5)"]
      CODEBOOK["Codebook registers<br/>2^n distinct values<br/>(A: F9 cl.1/15)"]
    end

    SRAM["SRAM: KV cache,<br/>scratch, norms<br/>(B: not patented,<br/>must exist)"]
  end

  PCIE --> CTRL
  CTRL --> WL
  CTRL --> MUL
  ACT --> MUL
  M0 & M1 & MD --> SER --> MESH --> ROMARR
  WL --> ROMARR
  ROMARR --> PRE --> SA --> DES --> ADD --> ACT
  OVR -.-> FT
  LOSRAM --> LOLOGIC --> ADD
  CODEBOOK -.-> DEC
  DEC -.-> ADD
  SRAM <--> CTRL
  ADD <--> SRAM
  DDR <--> PCIE
```

**Design note on the mermaid** `[HYPOTHESIS]`: the `MESH → ROMARR` and `ROMARR → SA` arrows are both drawn as single arrows, but they are the *same* physical wire in the read direction. The mesh rail carries the product into the cell's drain; the cell's source is the bit line that the SA reads. That is exactly the FIG. 4 topology of F1 and it is why the cell needs no storage element of its own.

### 5.3 One decoded token — dataflow

`[FACT]` for the steps; `[ESTIMATED]`/`[HYPOTHESIS]` for the numbers and the scheduling.

```
token t, layer L, projection P (e.g. q_proj, shape [4096 out, 4096 in])

 1. ACT read            x[1×4096] fp8 from activation SRAM
                        (B) F1 needs a live input per multiplier (¶0046);
                            nothing in the patents stores activations, so an
                            SRAM must exist. F6 never claims it.
 2. Broadcast x         x fanned to 2^b multipliers of each macro
                        (A) F1 cl.1 "input-coupled to an input"
 3. Multiply            p_i = x·v_i for i=0..2^b−1, in parallel
                        (A) F1 cl.4;  b=3 → 8 products, b=4 → 16
 4. Serialize           each p_i bit-serial onto its mesh rail
                        (A) F1 cl.5/6, ¶0116
                        (C) necessary because the rail must drive
                            ~C/2^b bit lines; serialising cuts fan-out by b
 5. Select (in metal)   each of the 4096 weights in row r is already wired
                        to the rail of its own value; raising WL r connects
                        4096 cells, one per bit line
                        (A) F1 cl.1/8/12, FIG.4
 6. Sense               4096 bit lines → 4096 values p(w_j) = x·w_j
                        (A) F1 "read circuit"; (C) column-muxed, ratio S≈4–8
 7. Reduce              accumulate over the 4096 input positions
                        (A) F1 cl.13/14 (parallel adder / accumulator)
                        (B) F1 ¶0141: adder takes "five large vectors of
                            length X ... in a single clock cycle"
 8. Adapter add         y += (B·A)·x  from the FT portion
                        (A) F6 cl.9 / F8 cl.5, FIG.2 variant 210
 9. Epilogue            RMSNorm, RoPE, softmax, residual
                        (B) none of this is patented; must be conventional
                            logic. Absence is itself informative: Taalas
                            patents the *weight plane*, not the transformer.
10. Next layer          repeat; KV appended to SRAM
```

**Cycle budget** `[ESTIMATED]`:
```
weights per token   = 2 · N        (2 = MAC, but here 1 read per weight per
                                    matmul, and each weight is used once per
                                    token in batch-1 decode) → N reads
cycles per token    = f / tok_per_s
lanes required      L = N / cycles_per_token = N · tok_per_s / f
```
At `N = 8.03e9`, `tok/s = 17,000`, `f = 1 GHz`: `L = 136,510` lanes.
At `f = 500 MHz`: `L = 273,020`.

`[HYPOTHESIS]` The chip therefore has **~1.4–2.7 × 10^5 parallel read lanes**, i.e. a row of that many bit lines, and one token costs `N/L ≈ 29,400–58,800` read cycles. Falsifier: if the clock is much higher (e.g. 2 GHz) or the batch is >1, L drops proportionally and the "one huge row" picture is wrong — the design would instead be many smaller rows time-multiplexed.

### 5.4 Memory hierarchy

| Level | Technology | Size (est.) | Written when | Evidence |
|---|---|---|---|---|
| L0 weights | mask-ROM 1T cell, value in metal | 8.03e9 weights (24.1 Gbit at 3 b) | fabrication (2 metal masks) | (A) F1, F4; (B) F6 cl.19 "model core fabricated before … programming of the fine-tuning portion" |
| L0b high-precision weights | second ROM plane, 3 more bits, summed with ×8 | up to 8.03e9 more | fabrication | (C) see §6.3 — falsifier: if 6-bit is a single 64-rail plane, area would be 555 mm², which does not fit |
| L1 adapter | SRAM or embedded flash | 11–45 MB (rank 8–16 LoRA) | final test, or by user | (A) F6 cl.3/6, F8 cl.7–10; (E) §6.7 arithmetic |
| L1b codebook | registers, 2^n × m bits | <1 KB per macro | runtime | (A) F9 cl.1 |
| L2 KV cache | SRAM (or DRAM) | 0.13–1.07 GB depending on ctx/precision | runtime | (B) no patent covers it; required by the workload. (E) §6.6 |
| L3 host | DDR/HBM over PCIe | GB | — | (C) |
| L4 graph | instruction ROM | KB | fabrication | (A) F6 ¶0058 "stored instructions that define the graphs" |

`[HYPOTHESIS]` The absence of any patent on the KV cache, attention, or the graph scheduler is the strongest single signal about where Taalas believes the defensible IP is: **in the weight plane only**. Everything else is assumed to be conventional. It also means a competitor can copy the memory hierarchy without touching the claims.

---

## 6. Numeric sanity analysis

All numbers below are mine. Every cell shows its formula. Inputs: `N = 8.03e9` weights (HC1, Llama-3.1-8B, per the public figures summarised in `03_REPORTS/95`), `p_m = 40 nm` metal pitch (N6-class), `h = 54 nm` cell height (one contacted gate pitch, F4 ¶0063 "inter-row spacing … limited solely by the minimum allowed distance between the source and drain regions"), `815 mm²` die, `53e9` transistors, `17,000 tok/s`, `200 W`.

### 6.1 Cell counts

| Variant | Formula | b=3 | b=4 | b=6 |
|---|---|---|---|---|
| Mesh (F1) cells | `N` | 8.03e9 | 8.03e9 | 8.03e9 |
| Mesh rails per cell | `2^b` | 8 | 16 | 64 |
| Address-ROM bits (F2) | `N·b` | 24.1e9 | 32.1e9 | 48.2e9 |
| Analog ROM cells (F3), levels `L` | `N·b / log2(L)` | 8.03e9 (L=8) | 8.03e9 (L=16) | 8.03e9 (L=64) |
| Via-ROM cells (F4), `n_bl` bits/cell | `N` cells, `n_bl` cycles | 8.03e9 | 8.03e9 | 8.03e9 |

`[FACT]`-anchored: F1 and F4 both give exactly **one transistor per weight**; F2 gives `b` bits per weight; F3 gives `b / log2(L)` cells.

### 6.2 Die area — the number that decides the bit width

```
A_cell(mesh) = 2^b · p_m · h
A_ROM        = N · 2^b · p_m · h
```

| b | rails `2^b` | `A_cell` (nm²) | `A_ROM` (mm²) | % of 815 mm² |
|---|---|---|---|---|
| 2 | 4 | 8,640 | **69.4** | 8.5% |
| 3 | 8 | 17,280 | **138.8** | 17.0% |
| 4 | 16 | 34,560 | **277.5** | 34.0% |
| 5 | 32 | 69,120 | **555.0** | 68.1% |
| 6 | 64 | 138,240 | **1,110** | 136% ✗ |
| 8 | 256 | 552,960 | **4,440** | 545% ✗ |

`[ESTIMATED]`. **This table is the single most useful result in this document.** It says:

1. A *flat* mesh cannot exceed `b ≈ 4` and cannot reach `b = 6` at any plausible die size.
2. HC1's publicly reported **3-bit base type** lands at 138.8 mm² = 17% of the die — a comfortable fit that leaves 676 mm² for logic, SRAM and the second plane.
3. A **4-bit** part (HC2, MXFP4) costs 277 mm² — twice the ROM area, still feasible.
4. The reported "mix of 3 and 6 bit" `[HYPOTHESIS]` is therefore **two 3-bit planes summed with a 1:8 weight**, not a 6-bit cell: `2 × 138.8 = 277.6 mm²`, exactly the cost of one 4-bit plane. Falsifier: a published die photo showing 64 parallel rails over a cell, or a claim to a 6-bit single-plane mesh — neither exists in the portfolio.

`[FACT]` independent corroboration: F4 ¶0041 says the via-ROM is "limited only by a metal pitch" of 24 nm at 3 nm and 20 nm at 2 nm. At `p_m = 20 nm`, `b=4`: `8.03e9 · 16 · 20 · 27 = 69.4 mm²` — a 4× shrink just from the node. This is why the architecture is a *node-scaling* play: the ROM shrinks quadratically with pitch while the multipliers do not.

### 6.3 Why not `b = 8`?

`[ESTIMATED]` At `b=8` the flat mesh is 4,440 mm². Even a hierarchical two-level mesh (`4 rails × 4 rails`, two transistors per cell, `A = N·2·4·p_m·h = 138.8 mm²`) would need **two sequential reads per weight** and a 16× scaling adder — which is exactly the 3+3 composition in §6.2. So:

```
hierarchical 8-bit cost = 2 planes × (N · 4 · p_m · h) = 138.8 mm²
                        + 4× scaling adder on the second plane
                        + 2× the read cycles
```
`[HYPOTHESIS]` Taalas stops at 6 bits for this reason: the third plane's adder and cycle cost outweighs the accuracy gain, and they say so publicly ("some quality degradations").

### 6.4 Sense amplifiers and the sharing ratio

```
S = bit lines per sense amplifier          (column mux ratio)
N_SA = L / S
L = N · tok_per_s / f
```
| f | tok/s | cycles/token | `L` lanes | `N_SA` at S=1 | S=4 | S=8 |
|---|---|---|---|---|---|---|
| 500 MHz | 17,000 | 29,412 | 273,020 | 273,020 | 68,255 | 34,128 |
| 1.0 GHz | 17,000 | 58,824 | 136,510 | 136,510 | 34,128 | 17,064 |
| 2.0 GHz | 17,000 | 117,647 | 68,255 | 68,255 | 17,064 | 8,532 |

`[ESTIMATED]`. `[HYPOTHESIS]` `S = 4…8` is the only way the per-lane transistor budget closes: at `S=1`, `53e9 / 136,510 = 388,000` transistors per lane, which is absurd for a sense amp + adder; at `S=8` the budget is still 3.1M/lane, so the 53e9 figure must be dominated by something other than the readout (see §6.5).

The analogue of the sharing ratio for Norn's ADC question (`03_REPORTS/95` §7.2) is exactly this `S`: **Taalas does not need ADCs because the value arrives as a selected digital word; the "conversion" is a mux.** A Norn crossbar needs `S` to be as large as Taalas' column mux, and that is the fair comparison, not 1:1.

### 6.5 Where the transistors actually are

```
53e9 total − 8.03e9 cells = 44.97e9 support transistors
support per parameter      = 5.60
```
`[ESTIMATED]`. Candidate explanations, in order of plausibility:

1. **SRAM.** 45e9 transistors at 6T/bit = 7.5e9 bits = **937 MB** of SRAM. That is enough for a 1–2k-token KV cache (§6.6) plus scratch. Area at ~0.021 µm²/bit = 157 mm². This closes the budget with 138 (ROM) + 157 (SRAM) + 520 (logic) = 815 mm².
2. **Mesh drivers and repeaters.** A rail that spans a 12 mm die at 40 nm needs repeaters every ~1 mm; 8 rails × 8.03e9/… — this is real but is counted in the logic area, not separately.
3. **The 53e9 number is marketing-rounding** and includes every device in the arrays.

`[UNKNOWN]` which. `[HYPOTHESIS]` (1) is most likely, which implies **HC1 has of order 1 GB of on-die SRAM** — a claim no public source makes, and a falsifiable prediction (a die photo should show large SRAM banks roughly the size of the ROM plane).

### 6.6 KV cache — the constraint nobody patents

```
KV bytes = 2 · layers · n_kv_heads · d_head · ctx · bytes_per_elem
Llama-3.1-8B: layers=32, n_kv=8, d_head=128
```
| ctx | fp16 | fp8 | int4 |
|---|---|---|---|
| 2,048 | 268 MB | 134 MB | 67 MB |
| 4,096 | 537 MB | 268 MB | 134 MB |
| 8,192 | 1.07 GB | 537 MB | 268 MB |
| 32,768 | 4.29 GB | 2.15 GB | 1.07 GB |

`[ESTIMATED]`. `[HYPOTHESIS]` At 815 mm² the chip can hold ~0.9 GB of SRAM (§6.5), so **8k context at fp8 is at the edge and 32k is impossible on-die**. Either context is short (2–4k), or KV lives in external DRAM (which would explain a large part of the 200 W and of the 1.465 pJ/param), or KV is quantised to 4 bits. Falsifier: a published context-length spec ≥ 32k with no external memory.

### 6.7 Adapter size — and an inconsistency in the spec

```
LoRA params/layer = r · (Σ_in d_in + Σ_out d_out)
7 projections, d=4096, ffn=14336:
  q,k,v,o : r·(4096+4096) × 4 = 32,768 r
  gate,up : r·(4096+14336) × 2 = 36,864 r
  down    : r·(14336+4096)     = 18,432 r
  total                        = 88,064 r per layer
× 32 layers, r=8  → 22.5e6 params  → 22.5 MB @8b, 11.3 MB @4b
× 32 layers, r=16 → 45.1e6 params  → 45.1 MB @8b, 22.5 MB @4b
```
`[ESTIMATED]`. As a fraction of 8.03e9: **0.28% (r=8) to 0.56% (r=16)**, i.e. **180–360× smaller**.

`[FACT]` `WO2026044403A1` ¶0038 claims the FT set is "between 10^6 and 10^9 times smaller". That would be 8 to 8,000 parameters — four to six orders of magnitude below any real LoRA. **The spec's own number is inconsistent with its own claim 5 (LoRA).** This is worth raising with counsel because it affects nothing legally (claim 1 does not recite a ratio) but it affects credibility and it signals the drafter was thinking of a *scalar per layer* or a *bias set*, not a full LoRA.

### 6.8 Energy decomposition — where the 1.465 pJ goes

```
system energy/token   = 200 W / 17,000 tok/s = 11.76 mJ
per weight-token      = 11.76e-3 / 8.03e9    = 1.465 pJ
```

Array-level estimate `[ESTIMATED]`:
```
C_bitline ≈ 200 µm × 0.2 fF/µm            = 40 fF
E per weight read ≈ C_bl · V² / 2^b        (rail shared by 2^b bit lines)
  at V=0.7, b=3 : 40e-15 · 0.49 / 8        = 2.45 fJ
  at V=0.7, b=4 : 40e-15 · 0.49 / 16       = 1.23 fJ
```
So the array is **~2 fJ** and the system is **1,465 fJ** — a ratio of ~600×. `[HYPOTHESIS]` Therefore **>99% of Taalas' energy is outside the ROM plane**: clock tree, SRAM/KV traffic, external memory, and leakage. This is the same conclusion `03_REPORTS/95` §4 reached from a different direction ("the error sits in the common data-movement term"), and it is the most important number for Norn because it says the *memory device* is not where the energy is decided.

Falsifier: if the array were the dominant term, the per-weight energy would scale with `1/2^b` and with `p_m`; a published power breakdown showing array dominance would refute this.

### 6.9 Mask economics

```
full N6 mask set ≈ $15–25M (industry range)
upper-metal subset ≈ 2 masks
patent says upper-metal masks are 10–100× cheaper than "underlying circuitry"
⇒ 2-mask respin ≈ $0.3–2M  + 2 months
```
`[ESTIMATED]`, anchored on `[FACT]` F1 ¶0051. Consequence: a bespoke model per customer is economically sane only at volumes where `$0.3–2M / N_units` is acceptable — at 10k units that is $30–200/unit of NRE, which is the actual bar for a B2C PCIe product.

---

## 7. Norn technology table

Applicability judged against a **cheap B2C PCIe card**: consumer price, one model family (or a small set), no per-unit calibration lab, no rack, ~75–300 W, and a supply chain that cannot absorb a mask respin per customer.

| Technology | What it buys | Applicability to cheap B2C PCIe | Cost / complexity | Patent-risk flag (and the element to avoid) | Prototype first |
|---|---|---|---|---|---|
| **Table-lookup MAC via mesh (F1)** | Removes the multiplier and the weight fetch entirely; 1T/cell; energy set by wires not by MACs | **Medium.** Requires a mask per model — wrong for a card that must run the model the user already has. Fits only an OEM-fixed model. | 2 masks + a 138–277 mm² ROM plane; no writable weights | **HIGH.** Claim 1 needs *all three*: a set of multipliers, a connectivity mesh, and cells "coupled, via the connectivity mesh, to a multiplier that outputs a product". A crossbar that computes *in* the cell (no upstream `2^b` multiplier bank, no mesh to the cell) is outside it — but a design that pre-computes `2^b` products and routes them is squarely inside. | A 16-multiplier + mux + 1T-array macro in an FPGA/MPW to measure the mux/mesh delay. Not the ROM. |
| **Address + mux table lookup (F2)** | Same multiplication collapse with ordinary ROM/SRAM; no exotic metal | **High.** This is the only member of the compute pair that can be built on a standard foundry flow with a normal memory compiler. | `2^b`:1 mux per lane; `b` bits/cell | **HIGH.** Claim 1 is a *method*: multiplying all values, storing addresses, reading them, selecting. Any "precompute all quantisation levels, then look up" scheme reads on it. Element to avoid: storing an address that *selects among multiplier outputs* — i.e. don't store indices into a precomputed product table; store indices into a *value* table (that is F9, different claim). | Yes — first. A 4-bit, 16:1 mux-lane in RTL, measured for delay/area at the target node. |
| **Via-programmed 1T ROM (F4)** | Density at metal pitch; zero extra process steps; one mask to reprogram | **Medium-low** for B2C (mask per model), **high** as the storage half of an OEM part | 1 via mask; diode needs a counter-doped plug (reuses well implant) | **MEDIUM.** Claim 1 is structural and narrow: "first bit line routed over the bit terminal and not coupled; second bit line routed over … and coupled". A ROM that uses *one* bit line per cell, or that programs by implant rather than via, avoids it. Claim 4 ("connection represents a multi-bit value") is the one to watch. | The cell itself: a 4-bitline 1T cell with diode plug in a test chip, measured for leakage and read margin. |
| **Multibit analog ROM (F3)** | 2–4 bits per transistor, no new process, hundreds of Gbit on die | **Low.** Noise, per-part calibration, and an NN decoder make it a data-centre technology, not a consumer one. | N LDOs + N comparators per bit line; needs F7 or F8 to work | **MEDIUM-HIGH.** Granted. Claim 1: "connecting a first node … to a first supply voltage node … selected from a plurality of supply voltage nodes". Avoid wiring a cell terminal to *one of several regulated rails to encode a value*. Reading a cell with a comparator ladder is *not* claimed alone. | Do **not** prototype as a product. Prototype only the comparator-ladder readout as a characterisation vehicle for Norn's own ReRAM. |
| **Inverter-loop RAM (F5)** | Dense writable memory from logic devices, mixable with logic | **Medium.** Attractive for the adapter store and KV *if* the refresh energy is low. Untested at array scale. | 3–9 inverters/cell; counter/CDR readout; 450 mV rail | **MEDIUM.** Claim 1 is "a set of loops of inverters … write circuit … read circuit" — broad but limited to *ring* cells. A conventional 6T SRAM or a 2T gain-cell avoids it. Avoid storing a value as an *oscillation state*. | A 16×16 ring array with a shared counter, measuring retention and pJ/bit vs 6T SRAM at the same node. |
| **Encoder/decoder denoiser (F7)** | Lets a noisy dense memory be used at 2–4 bits/cell; relaxes analog design | **Low as a hardware block** (extra NN, extra latency, needs training data). **High as an idea** for Norn's ReRAM if drift is the limiter. | Two small NNs + ROM for their weights (<10% of array) | **MEDIUM.** Claim 1 needs *both* an encoder and a decoder around a multi-value array. A read-only-side calibration (decoder only) is claim 12, narrower. Avoid the pair, or avoid the "encoder increases dimensionality" element (claim 2). | Simulation only: train a 1.5×-expansion autoencoder against Norn's measured ReRAM noise; measure dB recovered per bit of overhead. This is the cheapest high-value experiment in the table. |
| **Model core + LoRA portion (F6)** | One mask set serves many customers; adapter is writable | **High** — this is the only commercially viable shape for a B2C part: fix the base model, ship the adapter per customer/application | mask ROM + 11–45 MB writable; override table; status register | **HIGH.** Claim 1 is only "hard-wired model core + programmed fine-tuning portion". Very broad. Claim 6 adds "first memory denser than second". Avoid marketing a *mask-ROM base model plus a separately-programmed adapter store* as the product architecture; a single writable memory holding both base and adapter avoids claim 6's density relation but may still hit claim 1. | Prototype the *software* half now: base in a quantised read-only blob, adapter in a small writable buffer, override table, status register. Zero silicon. |
| **Codebook registers (F9)** | Re-quantise the whole model by rewriting 2^n registers; dtype change without respin | **Very high.** Cheapest, most portable idea in the portfolio; works with any memory, including Norn's ReRAM. | A register file + mux/mesh; `n` bits/weight | **MEDIUM.** Claim 1 needs registers + address cells + a selection circuit. If Norn stores values (not indices) in the array, it is outside. Claim 15 (change quantization by rewriting registers) is the one that could bite a *calibration* scheme — avoid describing calibration as "rewriting a codebook of distinct values". | Immediately: implement weight quantisation as a codebook (k-means per tensor) and measure accuracy vs uniform. Pure software, one day. |
| **Fine-tune against memory noise (F8)** | Recovers accuracy lost to a noisy memory without changing the memory | **High technical value, HIGH legal risk.** It is a *method* claim covering exactly what a Norn calibration flow would do. | On-chip or factory training loop; adapter store | **HIGHEST.** Claim 1: "adding a model … trained on the architecture after being added … fine-tuning to counteract performance degradation attributable to the first memory set". Any documented "train the model on the actual noisy part" flow reads on it. Mitigation is a design choice, not a legal one: calibrate a *readout transform* (F7 claim 12 shape) rather than model weights, or do the compensation in the host driver outside the "computing architecture". | Prototype the *measurement*: characterise per-die noise, then compare (a) readout-transform compensation vs (b) weight fine-tuning, on accuracy and cost. Decide the architecture from the data, with counsel in the room. |
| **Bit-serial readout + serializers (F1 cl.5/6, ¶0046)** | Cuts mesh fan-out by `b`; one wire carries `b` bits over `b` cycles | **Medium.** Useful for any wide-fanout analogue bus — including Norn's column readout. | Serialiser per source, deserialiser per sink, timing | **LOW-MEDIUM.** Dependent claims only; easy to avoid by reading in parallel. | Include in the mux-lane prototype: measure parallel vs 4-cycle serial at the same wire length. |
| **Diode-clamped bit line (F4 cl.2/6)** | Stops reverse leakage in a shared-bit-line ROM; free (well implant) | **High for any 1T array**, including Norn's if it uses a shared line. | One extra implant region, no mask | **LOW.** Structural and specific to a via-programmed ROM. | Fold into the ROM cell test chip. |

### 7.1 The three things Norn should take, and the three it should not

`[HYPOTHESIS]`, stated as engineering advice, not legal advice:
- **Take:** (i) the *idea* that the multiplier can be replaced by a select — because Norn's crossbar already does this physically with Ohm's law, and the honest comparison is select-vs-conductance, not MAC-vs-MAC; (ii) the codebook (F9) as a pure-software re-quantisation and calibration handle; (iii) the denoiser (F7) as a *simulation* programme, since Norn's ReRAM drift is the analogue of Taalas' bias noise.
- **Do not take:** (i) mask-programmed weights for a consumer card — the economics only work at OEM volumes with a fixed model; (ii) the analog multibit ROM — it trades a problem Norn already has (analogue noise) for the same problem with worse materials; (iii) "fine-tune the model against the chip" as a public architecture story, given F8.

---

## 8. Patent-risk flags and questions for counsel

**Not legal advice.** These are engineering observations about which claim *elements* would have to be avoided, for a attorney to evaluate.

### 8.1 Risk summary

| Rank | Patent | Why it is the risk | Element that must be absent |
|---|---|---|---|
| 1 | **WO2026044403A1 / US20260057301A1** (F8) | Method claim over "train the model on the chip against that chip's memory noise". Covers a *process*, so it is infringed by how Norn calibrates, not by what it ships. Broad, recent, and the applicant clearly intends to enforce the commercial model. | "fine-tuning the machine learning model to counteract performance degradation … attributable to the first memory set" — i.e. modifying *model parameters* in response to *measured memory error* on the deployed part. |
| 2 | **US20250238726A1** (F6) | Claim 1 is two nouns and a purpose: hard-wired model core + programmed fine-tuning portion. Almost any "ROM base + writable adapter" product reads on it. | The *combination* of a fabrication-fixed core and a later-programmed fine-tuning portion. A single writable memory for both, or an adapter that is not "for a fine-tuned ML model", is outside. |
| 3 | **US20250123802A1** (F1) | Claim 1 covers any system with (a) a set of multipliers, (b) a mesh, (c) cells each wired via the mesh to the multiplier for its value. This is the canonical description of a table-lookup MAC. | The **upstream multiplier bank**. If the multiply happens *inside* the cell (Ohm's law) and the cell is not "coupled, via the connectivity mesh, to a multiplier", claim 1 is not met. This is Norn's natural position and should be documented as such. |
| 4 | **US20250225198A1** (F2) | Method claim over "multiply all values, store addresses, read addresses, select". A software or firmware look-up-table GEMM could read on it. | Storing **addresses that select among multiplier outputs**. Storing values, or storing indices into a *value* codebook (F9), is a different act. |
| 5 | **US20260023566A1** (F9) | Claim 1: registers + address cells + selection circuit. Any indirection layer between a small value table and a large index array. | The **register file of distinct values** feeding a selector. Direct value storage avoids it. |
| 6 | **US12712039B2** (F3, granted) | Granted, so the claim text is settled. Narrow in practice: it requires a *cell terminal mask-wired to one of several regulated rails*. | Wiring a cell's drain/gate to one of N supply rails to encode its value. Ordinary analogue storage (charge, conductance) does not read on it. |
| 7 | **US20260150278A1** (F4) | Structural, narrow. | Multiple bit lines over one bit terminal, programmed by via presence. |
| 8 | **US20250029671A1** (F5) | Narrow to ring cells. | Storing a value as a ring-oscillator oscillation state. |
| 9 | **US20250028935A1** (F7) | Requires *both* encoder and decoder around a multi-value array. | The encoder (dimensionality-increasing) half. A decoder-only readout calibration is claim 12 and is narrower. |

### 8.2 Questions for a patent attorney

1. **F8 scope.** Does claim 1 of `WO2026044403A1` require that the fine-tuning happen *on* the computing architecture, or does fine-tuning on a host that models the same memory also infringe? The claim says "trained on the computing architecture after being added to the computing architecture" — I need to know whether a host-side calibration pass that writes back an adapter is inside or outside.
2. **F6 claim 1 breadth.** Is "hard-wired model core … and a programmed fine-tuning portion" novel enough to survive, given that "ROM for base + RAM for patch" is an old pattern (microcode patches, FPGA bitstreams, eFuse trimming)? What is the prosecution history of `US20250238726A1` — has the examiner cited microcode-patching art?
3. **F1 vs in-cell multiply.** Please confirm my reading that a crossbar which computes `x·w` by Ohm's/Kirchhoff's law *inside* the cell, with no `2^b` multiplier bank and no mesh, does not practise claim 1 of `US20250123802A1`. If the examiner later broadens to "a set of multipliers" including the cell itself, that reading collapses.
4. **F2 method claim and software.** Claim 1 is a method with no hardware limitation beyond "multiplier circuits". Does a GPU kernel that precomputes `2^b` products and then gathers them by index infringe? If yes, this claim is far broader than it looks.
5. **F3 EP vs US divergence.** `EP4732280A1` claim 1 lacks the "selected from a plurality of supply voltage nodes" limitation present in the granted US claim 1. If the EP grants as filed, is the EP scope broad enough to cover *any* cell whose terminal is biased by one of several regulated voltages — including a Norn cell whose read bias is chosen from a bandgap ladder? This is the one place where the EP family is materially wider than the US.
6. **Prosecution history.** For each of F1, F2, F3, F6, F8: what was cancelled or narrowed, and are there estoppel-creating statements about "the multiplier bank" or "the mesh" that I can rely on? (I could not read any file wrapper — §10.)
7. **Canadian siblings.** `CA3307755A1`, `CA3299111A1`, `CA3299101A1`, `CA3299108A1` are text-less on Google Patents. Canadian practice often allows broader functional claiming. Please pull the CIPO records and tell me whether any CA claim is broader than its US counterpart — particularly for F1, where a broader CA claim would change the design-around.
8. **F8 priority / written description.** The spec's own "10^6 to 10^9 times smaller" figure is inconsistent with the LoRA embodiment it claims. Does that create a written-description or enablement vulnerability for claim 5, or is it immaterial because no claim recites the ratio?
9. **F9 and calibration.** If Norn characterises a die and writes a *codebook of distinct conductance values* into a register file, does claim 15 ("modifying the set of values in the set of registers to alter a quantization") read on that? Distinguish "re-quantisation for accuracy" from "calibration for drift".
10. **Freedom to publish.** Norn intends to publish measurements. Is there any claim in F1/F2/F7/F8 that a *published description* of the technique could be said to induce infringement, or that would make a defensive publication ineffective as prior art for later Taalas continuations?
11. **Continuations.** All eight non-granted US families are pending. What continuations are likely, and is there a `[FACT]`-based way to predict new claim sets from the specification's unclaimed embodiments (e.g. the "optical connections" line in F1 ¶0104, or the "transmission over links" line in F7's EP sibling ¶0062)?
12. **AMD acquisition.** AMD announced acquisition of Taalas (2026-08-06, per `03_REPORTS/95`). Does the portfolio transfer, and does an AMD-owned Taalas change the enforcement posture toward a small competitor? (Business question, but it drives the risk weight.)

---

## 9. Open technical questions

Grouped by whether the answer changes a Norn decision.

**Would change a decision**
1. `[UNKNOWN]` **How many rails per cell does the production mesh actually use?** §6.2 shows `2^b` rails is the binding area constraint. If Taalas uses a folded/hierarchical mesh at 4 rails per cell, my 138/277 mm² numbers are 2–4× too high and the whole "3 bits because of area" story is wrong.
2. `[UNKNOWN]` **Is the readout column-multiplexed, and at what ratio `S`?** This is the direct analogue of Norn's ADC-sharing question, and it is the number that decides whether a "digital select" architecture beats an "analogue accumulate" one on energy.
3. `[UNKNOWN]` **Where is the KV cache, and what is the context length?** A 32k-context claim with no external memory would falsify §6.6 and imply a memory technology nobody has patented.
4. `[UNKNOWN]` **What exactly is the 3-bit/6-bit mix?** Two 3-bit planes (§6.2) vs a 6-bit single plane vs 6-bit only on a subset of layers. Determines whether the 8B model really fits at 815 mm².
5. `[UNKNOWN]` **Does the denoiser (F7) exist in HC1?** The public claim is "fully digital, no noise", which would mean F3/F5/F7 are *future* silicon. If so, the granted patent is not the shipped mechanism, and the risk ranking in §8 changes.

**Would change a design detail**
6. `[UNKNOWN]` The multiplier implementation: 4-bit integer array, LUT, or analogue? F1 lists all three and chooses none.
7. `[UNKNOWN]` Serialiser depth: 1 bit/cycle or 2? Affects mesh fan-out by 2×.
8. `[UNKNOWN]` The exact diode in F4: Schottky or PN, and its reverse leakage at temperature.
9. `[UNKNOWN]` Ring-cell retention and refresh: does `US20250029671A1` need a keep-alive clock, and at what energy per bit?
10. `[UNKNOWN]` The adapter rank actually shipped (r=8? 16? 64?) — determines whether the FT portion is 11 MB or 180 MB.
11. `[UNKNOWN]` Whether the override mechanism (F6 ¶0054) is an address table in SRAM or a second read port in the mesh. The patents never say, and it is the hardest part to build.

**Would change nothing but is interesting**
12. `[UNKNOWN]` Why F1's family has EP+KR but F2's does not.
13. `[UNKNOWN]` Why the mask-ROM family (F4) is US/WO/TW only, given it is the physical cell for the whole product.
14. `[UNKNOWN]` The "optical connections" embodiment in F1 ¶0104 — is it a real programme or boilerplate?
15. `[UNKNOWN]` Whether `WO2025076622A1`'s "ceased" status is a docketing artefact or a real abandonment of the PCT (national phase appears to have been entered in EP/CN/KR, so the latter is unlikely).

---

## 10. Sources and fetch status

### 10.1 Primary sources read in full

| Document | Route | Result | Notes |
|---|---|---|---|
| US20250123802A1 | `patents.google.com/patent/…/en` | **200**, 698 KB HTML | description 153 ¶, 20 claims, 19 figures |
| US20250225198A1 | same | **200**, 401 KB | 96 ¶, 24 claims, 4 figure sheets |
| US12712039B2 | same | **200**, 181 KB | granted text, 31 claims, 11 figures |
| EP4732280A1 | same | **200**, 168 KB | 31 claims; **claim 1 broader than US** |
| US20260150278A1 | same | **200**, 111 KB | 64 ¶, 21 claims, 4 figures |
| US20250029671A1 | same | **200**, 525 KB | 128 ¶, 20 claims, 9 figures |
| US20250238726A1 | same | **200**, 173 KB | 73 ¶, 22 claims, 4 figures |
| US20260023566A1 | same | **200**, 241 KB | 89 ¶, 20 claims, 4 figures |
| WO2026044403A1 | same | **200**, 130 KB | 135 ¶, 23 claims |
| WO2025076622A1 | same | **200**, 440 KB | 20 claims, identical to US F1 |
| WO2025147771A1 | same | **200**, 232 KB | 24 claims, identical to US F2 |
| CN122055698A | same | **200**, 199 KB | 20 claims, English translation |
| KR20260088579A | same | **200**, 343 KB | 20 claims, Korean + machine translation |
| KR20260127431A | same | **200**, 186 KB | 22 claims, Korean + MT |
| CN122514749A | same | **200**, — | 24 claims |
| US20250029669A1 | `r.jina.ai` proxy | **200**, 219 KB | pre-grant twin of US12712039B2; used to cross-check claim wording |
| US20250028935A1 | `r.jina.ai` | **200**, 137 KB | 24 claims; 1.5×/3-bit example |
| US20260057301A1 | `r.jina.ai` | **200**, 86 KB | 23 claims, US twin of WO2026044403 |
| EP4732191A1 | `r.jina.ai` | **200**, 61 KB | description only; **claims not in fetched text** |
| WO2025017539A1 | `r.jina.ai` | **200**, 189 KB | 31 claims, EP-style broader wording |
| CN121844381A | `r.jina.ai` | **200**, 124 KB | F3 family, Chinese |
| KR20260083288A | `r.jina.ai` | **200**, 225 KB | F3 family, Korean + MT |
| EP4732279A1 | `r.jina.ai` | **200**, 100 KB | F5 description; claims not in text |

### 10.2 Failed or partial fetches

| Document | Attempts | Status | What I did instead |
|---|---|---|---|
| **CA3307755A1** | 3 | **200 but bibliographic only** — page has `<section itemprop="application">` and no description/claims | Recorded title/priority/filing/publication/status (§3.10). Content assumed to match US F1; **not verified**. |
| **CA3299111A1** | 2 | same | Bibliographic only. |
| **CA3299101A1** | 2 | same | Bibliographic only. |
| **CA3299108A1** | 2 | same | Bibliographic only. |
| US20250028935A1 (direct) | 1 | **503** (Google rate-limit) | Retrieved via `r.jina.ai` proxy; full text + claims obtained. |
| US20260057301A1 (direct) | 3 | **503** | `r.jina.ai` proxy. |
| EP4732279A1 (direct) | 3 | **503** | `r.jina.ai` proxy. |
| WO2025017539A1 (direct) | 2 | **503** | `r.jina.ai` proxy. |
| `patents.google.com/?assignee=Taalas+Inc` (HTML) | 3 | **503**; the XHR JSON endpoint returned `503` for `assignee:` queries | Queried `patents.google.com/xhr/query?url=assignee%3D%22taalas+inc%22` **via the `r.jina.ai` proxy**, which returned the 18-result structured JSON. Pagination did not advance (page 1 == page 2), so the 18 unique results are the complete assignee set as indexed on the date read. |
| `patents.justia.com` | 2 | **403** (Cloudflare) | not used |
| `freepatentsonline.com` | 2 | **403** | not used |
| `worldwide.espacenet.com` | 1 | **403** (Cloudflare) | not used |
| Google Patents **file wrappers / prosecution history** | — | not attempted | `[UNKNOWN]` — §8 Q6 is unanswered by design |
| CIPO records for the four CA applications | — | not attempted | `[UNKNOWN]` — §8 Q7 |
| Legal status beyond Google's label | — | not verified | Google states its status is "an assumption and is not a legal conclusion" |

### 10.3 Secondary sources relied on (not patent text)

- `/home/meth/NORN/03_REPORTS/95_TAALAS_EXTERNAL_CALIBRATION.md` — HC1 die area 815 mm², 53e9 transistors, 17,000 tok/s, ~200 W, N6, 3-bit base / 3-6 mix, 8.03e9 parameters, 2-mask respin, 2 months. Used **only** as the numeric anchor for §6; every derived number there is my arithmetic on those inputs, not a Taalas statement.
- No other secondary source was used for mechanism. The 2026-10 secondary write-up cited in `03_REPORTS/95` §2 was **not** read for this document, and its "16 precomputed products + pass transistors" reading is independently consistent with F1 but is *not* what this document relies on.

### 10.4 What this document does not contain

- No claim charts (element-by-element mapping to a Norn product) — that is attorney work.
- No prosecution history.
- No non-US claim text except EP4732280A1 (which I read because it is the one place scope diverges) and the CN/KR translations of F1/F2/F6, which I checked only for claim *count* and claim 1 wording.
- No figure redrawn from a source I could not open. Every figure shown or described is from a document listed in §10.1.

---

## Appendix A — glossary of the named concepts, resolved

Requested by the brief; each entry is the precise finding, not a paraphrase of marketing.

| Term | Where it actually appears | Exact mechanism | Cost | Implication for the rest of the chip |
|---|---|---|---|---|
| **Configurable Connectivity Mesh** | F1 (title), cl. 8/9/10; F9 cl. 6 | Metal wires + vias (or programmable switches, or fuse/antifuse, or implant-programmed transistors) connecting each multiplier output to every cell holding that value. Configurable at fab (BEOL mask) or at runtime (switch state). | `2^b` rails per cell footprint; irregular fan-out needing trimmed drivers | The ROM plane and the *model* are the same artefact. Changing model = changing metal. Drives the whole "respin" business model. |
| **Multiply-Select-Add (MSA)** | **Not present in any Taalas text I read.** No occurrence of "MSA", "multiply-select", or "select-add" in any of the 24 documents. | — | — | The acronym is industry shorthand for the F1/F2 pipeline (multiply `2^b` → select → accumulate). Anyone citing it as Taalas terminology is paraphrasing. Use it only as a descriptive label, never as a quoted term. |
| **Parameter Encoding** | F2 (title), ¶0001–0015 | The weight is stored as an *index* into the multiplier bank, not as a value. Storage becomes `n` bits of address; arithmetic becomes a mux select. | `2^b`:1 mux per lane; `n`× the ROM bits vs 1T mesh | Makes the architecture buildable on a standard memory compiler; enables a *writable* array (F2 ¶0059), which F1 cannot be. |
| **Multibit High Density ROM** | F3 (title), cl. 1/9/15/22 | Cell terminal mask-wired to one of `N+1` LDO rails; value = connectivity state and/or conductivity state; read by comparator ladder, RC time, or VCO. | `N` LDOs + `N` comparators per bit line; per-part noise | Only worth it if the die is memory-bound; forces the denoiser (F7) and the per-part fine-tune (F8) into existence. |
| **Multiple Reference Biases** | F3 (title), cl. 6/12, FIG. 7 | The *same* regulator bank writes the cell and biases the comparator, so regulator drift cancels (¶0054, ¶0092). References sit at midpoints between levels. | one regulator per comparator | This is the actual invention in F3 — not the multibit cell (which is old) but the *shared-bias* offset cancellation. Anyone copying multibit ROM without copying this gets worse yield. |
| **Mask Programmable ROM** | F4 (title), cl. 7/8/17/26 | One via mask decides which of `n_bl` bit lines touches the drain. One mask, no extra steps. | one via mask; `n_bl` read cycles per cell | The physically real product cell. Everything else in the portfolio is a control or adaptation layer around this. |
| **Shared Connections** | F4 (title), cl. 10, ¶0048/¶0063 | Bit lines shared by a column, word line (poly gate) shared by a row, dummy gates isolate columns, source/drain spacing is the only row pitch. | — | Density is set by metal pitch and by the minimum SD spacing, i.e. by the *process*, not by the design. This is why the node shrink is a 4× area win (§6.2). |
| **Inverter Loop RAM** | F5 (title), cl. 1/5/6/13 | Odd ring of inverters; value = oscillation state (pattern / count / width); write by breaking the loop and injecting; read by counter/CDR/timer; supply ≤ `V_Tn+V_Tp`. | continuous switching energy; multi-phase write | If real, it removes the memory/logic area split (¶0056) — architecturally the most disruptive idea in the portfolio, and the least evidenced. |
| **Model Core + Fine-Tuning Portion** | F6 (title), cl. 1/6 | Fabrication-fixed mask-ROM core + later-programmed adapter store, combined at inference; override by address table; status register selects version. | 11–45 MB writable + override logic + dead core parameters | The commercial architecture. Everything else exists to make this sellable. |
| **LoRA / PEFT in hardware** | F6 cl. 9/18, F8 cl. 5 | Adapter is a low-rank pair applied in parallel with the frozen matrix (F6 FIG. 2 variant 210) or replacing it (variant 220/230); parameters live in the writable portion. | one extra small matmul + add per adapted layer | Requires a real datapath that F6 never specifies (¶0061 says "logic" only). `[UNKNOWN]` whether it is a separate array or reuses idle read cycles. |
| **Integrated Denoising Neural Network** | F7 (title), cl. 1/2/3/12 | Encoder expands dimensionality 1.5×, decoder contracts; trained as an autoencoder/VAE with the memory noise in the loop; encoder weights in single-value ROM < 10% of the array. | 1.5× storage overhead, offset by ≥3 bits/cell; read latency | Only pays above 2 bits/cell (claim 3 encodes this). Turns an analogue memory from "unusable" to "usable with a decoder", which is the whole analogue product line's premise. |
| **Noise Compensation** | F7 (denoiser) **and** F8 (fine-tune) — two different things | F7 compensates in the *readout path* (a decoder NN). F8 compensates in the *weights* (a PEFT adapter trained against the part's noise). | F7: latency + ROM. F8: training time + writable storage. | They are alternatives, and F8's FIG. 4 argues the charge-sharing cell needs *neither* (the transistor's own `V_T` drops out of the read). That is a strong hint about which F3 embodiment shipped. |
| **Hardware Implemented Codebook Pointers** | F9 (title), cl. 1/6/10 | Small register file of the `2^n` distinct values + large array of indices + mux (or mesh). Rewriting registers re-quantises the whole model. | register fan-out; `n` bits/weight | The only idea in the portfolio that is *useful without any Taalas silicon* — it applies to Norn's ReRAM, to a GPU, to anything. Highest immediate value, lowest legal exposure. |

---

*End of document. Prepared for engineering decision-making; not a legal opinion. All claim quotations are verbatim from the publications listed in §10.1 and are marked `[FACT]`.*

