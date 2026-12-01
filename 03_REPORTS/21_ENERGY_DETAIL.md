# Phase 5 — Energy Audit of Gate 3

**Status: SIMULATED.** Every joule in this document comes from a model whose
constants are ESTIMATED (Horowitz ISSCC-2014 45 nm, Walden/Murmann converter
figures) or ASSUMED (leakage density, NVM read multiple, device counts). Nothing
here is measured. There is no power meter on this machine and no silicon to
attach one to.

**Assignment.** Phase 5 §4: find out why Gate 3 fails at 7B (1.383× against a
1.5× threshold) instead of trying to make it pass.

**Answer.** Three defects, all in the model rather than the architecture:

1. **The KV cache was evicted to DRAM by an arbitrary 200 MB SRAM constant.**
   Fixing the constant, not the architecture, moves 7B from 1.383× to 2.197×.
2. **Gate 3 was computed at INT4 — the precision Gate 1 rejects.** At the INT8
   precision Gate 1 actually requires, 7B reaches **2.227×** even with Phase 4's
   pessimistic KV assumption, and **2.820×** with the KV cache on chip.
3. **Every one of those figures assumes 2 physical cells per weight.** An 8-bit
   analog weight needs 256 stable conductance states; the model's own note calls
   that "undemonstrated", and a buildable INT8 element is 8–16 cells (bit-slicing).
   At a coherent 16 cells/weight, INT8 falls to **1.726× and does not fit one die**
   (1,162–1,399 mm²); INT4 at the same device budget falls to **0.787×**. Both
   fail. See §4a and `reports/phase5/ANALOG_INT8_FEASIBILITY.md`.

Gate 3's Phase-4 verdict was a measurement of the wrong configuration twice over.
The corrected verdict is **CONDITIONAL PASS at 7B only at 2 cells/weight**, which
is the assumption the whole memory-technology argument rests on and the one thing
Phase 5 could not demonstrate. The binding constraint is array area (device count
per weight), not energy.

---

## 1. What Phase 4 actually measured

From `phase4/raw_data/a4_energy.json`, llama-7b / batch 1 / ctx 2048 / realistic,
per token:

| Component | nvm_digital | analog_multibit | analog_bitserial |
|---|---:|---:|---:|
| KV cache read | 10,737.4 µJ | 10,737.4 µJ | 10,737.4 µJ |
| weight read | 8,258.8 | 2,848.2 | 2,848.2 |
| accumulate | 714.4 | 282.4 | 286.7 |
| digital MAC | 428.6 | 168.9 | 168.9 |
| ADC | 0 | 27.7 | 41.5 |
| crossbar | 0 | 11.5 | 68.8 |
| DAC | 0 | 3.2 | 0 |
| TIA | 0 | 5.5 | 33.3 |
| controller | 35.7 | — | — |
| **dynamic total** | **20,198.6** | **14,144.2** | **14,246.8** |
| logic leakage | 25,303.0 | 7,431.1 | 10,263.1 |
| converter bias | 0 | 11,328.1 | 2,832.0 |
| **static total** | **25,303.0** | **18,759.2** | **13,095.1** |
| **total** | **45,501.6** | **32,903.3** | **27,341.9** |
| ratio vs digital | 1.000 | **1.383** | **1.664** |
| area | 263.5 mm² | 447.7 mm² | 244.9 mm² |
| tokens/s | 521 | 1,193 | 1,193 |

Two things are visible immediately and neither was stated in Phase 4:

**The KV-cache read is identical in all three architectures** (10,737.4 µJ) and
is 53% of the digital arm's dynamic energy and **75.9% of the hybrid's**. The
crossbar cannot touch it. Whatever the array does, three quarters of the hybrid's
dynamic budget is spent moving the same bytes the digital arm moves.

**The bit-serial advantage is entirely a converter-resolution artefact.** Its
dynamic ratio (1.418) is indistinguishable from multibit's (1.428). Its headline
1.856× came from being charged a 4-bit plane converter while multibit was charged
a 6-bit column converter. At equal resolution it falls to 1.373×.

---

## 2. Re-derivation and dimensional audit

`scripts/phase5/coordinator_energy_audit.py` re-implements the accounting from
`a4_energy.json` without importing the agent's arithmetic.

**Six dimensional invariants, all satisfied:**

| Invariant | Check |
|---|---|
| converters == tiles × cols / share | 270,336 == 270,336 |
| E_adc_per_conversion == FoM × 2^bits | 3.2 pJ == 50 fJ × 64 |
| converter static == n × 50 µW | 13.5168 W == 270,336 × 50 µW |
| ADC energy == cols × E_per_conversion | ✓ |
| logic leakage == (area − converter area) × 0.05 W/mm² | ✓ |
| static == leakage_w × duration_s | ✓ for every step in the sweep |

**One defect found in my own first implementation**, and it is the kind that
silently flatters the hybrid: Phase 4's `leakage_w` **already includes converter
bias**. At 7B multibit, 22.3836 W = 8.8668 W logic leakage + 13.5168 W converter
bias. My first version charged `leakage_w × duration` *and*
`converter_static_w × duration` as separate lines, double-counting 13.5 W — which
is most of the hybrid's static energy and would have made the array look far
worse than the model says. The accounting now splits one total into three named
parts and a test pins the split to the total.

---

## 3. Root cause 1 — the 200 MB SRAM budget

`phase4/scripts/agent4_energy.py` carries `sram_budget_bytes: float = 200e6`.
`kv_placement="auto"` then evicts the cache to DRAM once it exceeds that.

The 7B KV cache is 131,072 B/token at INT4 (`kv_bytes_per_token(4)`). At ctx 2048
that is **268.4 MB** — 68 MB over the budget. From that one constant, everything
downstream follows.

`scripts/phase5/coordinator_kv_placement.py`, llama-7b, R=32 as shipped:

| ctx | KV cache | budget arm | on-chip arm |
|---:|---:|---|---|
| 512 | 67 MB | 2.028× / 515 mm² | 2.028× / 515 mm² |
| 1024 | 134 MB | 2.098× / 582 mm² | 2.098× / 582 mm² |
| 2048 | 268 MB | **1.383× / 448 mm²** | **2.197× / 716 mm²** |
| 4096 | 537 MB | 1.204× / 448 mm² | 2.308× / 985 mm² ✗ |
| 8192 | 1,074 MB | 1.062× / 448 mm² | 2.385× / 1,521 mm² ✗ |

At ctx ≤1024 both arms are identical because the cache fits either way. The cliff
is exactly where 268 MB crosses 200 MB.

**This is not a free win and must not be presented as one.** Holding KV on chip
costs area — 268 mm² at ctx 2048, R=32 — and at ctx 4096 the resulting die is
985 mm², past the 858 mm² reticle limit. The honest statement is that Gate 3's
Phase-4 failure at 7B was a budgeting artefact, and that a genuine memory-hierarchy
decision (SRAM budget vs off-chip traffic) is a first-class design parameter that
Phase 4 never named. `reports/phase5/GATE2_SCHEDULING.md` reaches the same
conclusion from the geometry side: converter sharing R was never a parameter
Phase 4 justified.

---

## 4. Root cause 2 — Gate 3 was computed at INT4

`EnergyParams.weight_bits: int = 4` is the dataclass default, and Phase 4 never
overrode it. Gate 1 of the same phase then measured:

| Precision | PPL ratio (Qwen2.5-0.5B) | Verdict |
|---|---:|---|
| INT8 per-channel | 1.002 | PASS |
| INT8 group-128 | 1.001 | PASS |
| INT4 per-channel | 1.226 | FAIL |
| INT4 group-128 | 1.243 | FAIL |
| INT4 group-64 | 1.164 | conditional |
| INT4 group-32 | 1.117 | conditional |

So Gate 3 priced a design Gate 1 forbids. For a hybrid whose entire claim is
"read fewer weight bits from NVM", the weight width is the most load-bearing
parameter in the model: it sets both the NVM traffic the hybrid avoids and the
area the array occupies.

`scripts/phase5/coordinator_precision_frontier.py`, ctx 2048, batch 1, Phase 4's
own KV assumption (200 MB, spill):

| Model | w4 (Phase 4) | w8 (Gate 1's precision) | change | verdict at w8 |
|---|---:|---:|---:|---|
| Qwen2.5-0.5B | 2.367 | 2.719 | +0.353 | clears 1.5× in one die (55 mm²) |
| Llama-7B | **1.383** | **2.227** | **+0.844** | clears 1.5× in one die (804 mm²) |
| Llama-13B | 1.446 | 2.447 | +1.001 | clears 1.5× but needs 1,021 mm² |
| L3-100B | 2.800 | 5.143 | +2.343 | clears 1.5× but needs 7,853 mm² |

**Widening to INT8 makes the hybrid look better, not worse.** The mechanism is
the one the whole architecture rests on: the digital arm reads every weight bit
from NVM, the hybrid reads a summed current. Doubling the weight width doubles the
digital arm's NVM traffic and leaves the analog arm's read count unchanged, so the
gap widens. This is the strongest single piece of evidence for the architecture in
the whole project, and Phase 4 could not see it because it evaluated at a
precision its own accuracy gate had already rejected.

**But the headline number is the *weakest* configuration's number.** Every row in
the table above is computed at `analog_devices_per_weight = 2`, i.e. one
differential pair holding ~16 levels. That is a 4-bit device. An 8-bit device
needs 256 levels, and §4.1 shows what happens when the device budget is made
coherent with the precision. Audit D02 (CRITICAL) is correct about this, and the
"2.227× is the strongest evidence" framing has to be withdrawn: at a device count
that can actually hold 8 bits, the advantage is 1.73× and the die does not fit.

### 4.1 The catch: array area

An element holding 8 bits needs 256 distinguishable conductance states. No
ReRAM/PCM device demonstrates that across process spread at scale. The
conservative build is bit-sliced: a differential pair per bit = 2 devices per bit
= 16 devices per INT8 weight, i.e. 8× the cells. The model's default of 2 (one
differential pair, ~16 levels) is only defensible for 4-bit.

Llama-7B, INT8, KV on chip, gate = ratio ≥1.5 AND area ≤858 mm²:

| devices/weight | R=32 | R=64 | R=128 | R=256 |
|---|---|---|---|---|
| 2 (1 pair, 16 levels — 4-bit only) | 2.820× / 804 ✓ | 3.306× / 668 ✓ | 3.619× / 601 ✓ | 3.798× / 567 ✓ |
| 4 (2 pairs) | 2.581× / 889 ✗ | 2.982× / 753 ✓ | 3.234× / 686 ✓ | 3.377× / 652 ✓ |
| 8 (4 pairs) | 2.207× / 1,059 ✗ | 2.494× / 924 ✗ | 2.667× / 856 ✓ | 2.764× / 822 ✓ |
| 16 (8 pairs — bit-sliced INT8) | **1.711× / 1,399 ✗** | 1.878× / 1,264 ✗ | 1.975× / 1,196 ✗ | 2.027× / 1,162 ✗ |

**The verdict:** at 7B and INT8 the energy advantage survives even the most
conservative device budget (1.71× at 16 devices/weight, still above 1.5×). What
does not survive is the area — a bit-sliced INT8 array needs 1,162–1,399 mm²,
i.e. **1.4–1.6 dies**, and every INT8 configuration that fits one die assumes a
device with 16 or more programmable levels.

For 13B there is no passing configuration at INT8 in one die under any device
budget. 13B at INT4 passes (3.206× at 819 mm²) but INT4 fails Gate 1.

### 4.2 The honest way to state this

> At the precision Gate 1 requires (INT8), and with the KV cache on chip, a 7B
> hybrid shows a 1.7–2.8× modeled energy advantage over an NVM-resident digital
> accelerator, depending on how many physical devices an 8-bit analog weight
> costs. It fits one 28 nm reticle only if that cost is ≤8 devices per weight.
> This is a simulation result resting on assumed converter and leakage constants;
> it is not a measurement, and the device-existence assumption is unproven.

### 4.3 Every mm² above is in *energy-model area units*, not silicon

Audit D01 (CRITICAL) established that two scripts in this project answered "does
7B INT8 fit one reticle?" in opposite directions, 1.76× apart. The resolution
(`scripts/phase5/coordinator_area_law.py`, `reports/phase5/MEMORY_AREA_REPORT.md`
§3a) is that the energy model's area law — 20 nm feature, 12 F² cell, ×2.0
periphery, one device per bit — is a *comparability device inside a ratio*, not a
silicon estimate. It is applied identically to both arms, so a Gate-3 **ratio** is
not corrupted by its optimism; but its absolute areas may not be quoted as die
sizes.

| question | correct source | 7B INT8 answer |
|---|---|---|
| what does the energy ratio need? | energy model (this file) | 535 mm², consistent with both arms |
| what does the silicon need? | `coord_memory_area.json` | 248–548 mm² across mask ROM / 1T1R ReRAM at 6F² |
| does it fit 858 mm²? | either, now | **yes**, 0.29–0.64 dies |

The two laws agree to **2%** once the periphery convention is fixed (517.5 vs
527.7 mm²), because 12F²@20 nm = 4.800e-3 µm² and 6F²@28 nm = 4.704e-3 µm² are
2% apart — so the numbers in §4.1 are not wrong, they are merely *unnamed*. What
D01 also withdrew is a conclusion: the claim that writable memory costs the
single-die property was an artefact of adding the periphery fraction instead of
multiplying by it. At 6F², 7B INT8 on writable 1T1R ReRAM is **0.64 dies and
fits**. The mask-ROM argument must therefore rest on read energy and the absence
of a write path, not on area.

---

## 5. Sensitivity: which three parameters matter

`scripts/phase5/coordinator_energy_sensitivity.py`, 7B, ctx 2048 unless stated.

| Parameter | Range swept | Ratio range | Verdict |
|---|---|---|---|
| **Context length** (with 200 MB budget) | 128 → 32,768 | 1.964 → 0.914 | **decisive**; crossing at ctx 1880 |
| **Converter static bias** | 5 → 200 µW per 6-bit | 2.004 → 0.680 | **decisive** |
| **Sharing R** | 1 → 1024 | 0.118 → 2.042 | **decisive**; crossing at R=45 |
| ADC resolution | 4 → 8 bit | 1.866 → <1.0 | strong (via static + area) |
| Leakage density | 0.005 → 0.2 W/mm² | 0.87 → 2.20 | strong |
| NVM read multiple | 1× → 16× | 1.31 → 1.96 | helps the hybrid (reads fewer bits) |
| **ADC FoM** | 5 → 500 fJ/step | 1.38 → 1.37 | **irrelevant** (0.7% over 100×) |

The ADC figure-of-merit — the parameter most often argued about in CIM papers — is
irrelevant here to within 0.7% over a 100× range, because ADC *dynamic* energy is
27.7 µJ of a 14,144 µJ dynamic total. What matters is the converter's **static
bias** and its **area**, both of which are consequences of resolution and count,
not of FoM. This is worth stating loudly: optimising converter FoM is not the
route to a better architecture; reducing converter count and resolution is.

---

## 6. What would it take to reach 1.0× / 1.25× / 1.5× / 2.0×

**Corrected after audit D05.** The first version of this table was read off the
coarse sweep grid `SHARES = [8, 16, 32, 45, 64, 96, 128, 256]` in
`coordinator_energy_frontier.py`, with linear interpolation between sampled
points. Two of the four thresholds (`R ≥ 15`, `R ≥ 27`) therefore described
designs that were **never evaluated**. `scripts/phase5/coordinator_share_ladder.py`
now bisects on the integers, so every number below is a point that was actually
run. The grid values it replaces were 15 / 27 / 45 / 256; the true values at the
same bias are **16 / 26 / 43 / 512**.

7B, batch 1, ctx 2048, INT4, KV **spilling** (Phase 4's shipped default), converter
bias 50 µW per 6-bit converter, one 858 mm² die:

| Target | Smallest integer R | Ratio there | Area | Fits one die? |
|---|---|---:|---:|---|
| 1.0× | 16 | 1.029 | 718.0 mm² | yes |
| 1.25× | 26 | 1.273 | 515.3 mm² | yes |
| **1.5×** | **43** | **1.513** | **380.1 mm²** | **yes** |
| 2.0× | 512 | 2.042 | 194.2 mm² | yes |

The same table with the KV cache **held on chip** (the 2.2–2.6× scenario) is
strictly harder on area and easier on energy, because a resident cache removes the
DRAM traffic that both arms pay:

| Target | Smallest integer R | Ratio there | Area | Fits? |
|---|---|---:|---:|---|
| 1.0× | 7 | 1.017 | 1,696.1 mm² | **no** |
| 1.25× | 10 | 1.277 | 1,324.4 mm² | **no** |
| 1.5× | 14 | 1.547 | 1,070.9 mm² | **no** |
| 2.0× | 26 | 2.034 | 783.7 mm² | yes |

That inversion is the whole design tension in one table: **spilling the KV cache
is what makes the design fit**, and holding it is what makes the energy ratio
pass. ctx 2048 at 7B is the point where those two requirements cross.

Converter bias sensitivity, spilling, target 1.5×: 10 µW → R=9; 20 µW → R=18;
50 µW → R=43; 100 µW → R=86; 200 µW → R=171. At 100 and 200 µW **2.0× becomes
unreachable at any sharing ratio** (best 1.979 / 1.864), because the static bias
floor exceeds what the array can save.

**Is Analog CIM worth keeping below 1.5×?** Yes, on three grounds that survive
even if the energy advantage were zero:

1. **It costs ~1% of total energy** in the Phase-2 full-system accounting. The
   risk of carrying it is small. (Provenance: **SIMULATED**, from the Phase-2
   system model — not measured. An earlier version of this line said "measured,
   not assumed", which was wrong: there is no power meter and no silicon. Audit
   D04 caught it.)
2. **Latency and converter count** are architectural wins independent of joules:
   the same array reaches 1,193 tok/s where the digital arm reaches 521, because
   the NVM stream is 2.9× shorter (2,848 vs 8,259 µJ of weight reads).
3. **The advantage grows with NVM read cost** (§5), which is the direction real
   NVM points.

What does *not* survive: the claim that the advantage is large enough to justify
a new memory technology on its own. At 7B/INT8 the modeled advantage is 1.7–2.8×,
not the 10× a new-memory pitch needs, and it rests on a device (≥16 stable
analog levels) that has not been demonstrated.

---

## 7. Files

| Path | What |
|---|---|
| `scripts/phase5/coordinator_energy_audit.py` | independent decomposition + 6 dimensional invariants |
| `scripts/phase5/coordinator_gate3_equal.py` | re-cost bit-serial at equal converter resolution (matches Phase 4 exactly) |
| `scripts/phase5/coordinator_energy_sensitivity.py` | 9-parameter sweep |
| `scripts/phase5/coordinator_energy_frontier.py` | 2-D (R × converter bias) and (R × ctx) frontier |
| `scripts/phase5/coordinator_kv_placement.py` | prices KV-on-chip vs KV-in-DRAM |
| `scripts/phase5/coordinator_precision_frontier.py` | Gate 3 at INT4 vs INT8 × devices/weight × R |
| `tests/phase5/test_energy_scripts.py` | 17 tests, all passing |
| `raw_data/phase5/coord_energy_*.json`, `coord_gate3_equal.json`, `coord_kv_placement.json`, `coord_precision_frontier.json` | artifacts |

Every artifact carries `"provenance": "SIMULATED from ESTIMATED/ASSUMED constants;
no measured energy"`.
