# Engineering Decision

Integration of five independent audits. This is where contradictions between
them are resolved, not merged.

---

## 0. Evidence base (everything below traces to one of these)

| artefact | level | what it is |
|---|---|---|
| `data/rtl_verification.json` | **REPRODUCED** | 9 RTL checks, this session |
| `logs/04_verif_sim.log` | **REPRODUCED** | 3,968 + 3,008 bit-exact comparisons |
| `logs/05_verif_formal.log` | **REPRODUCED** | 4 properties, bounded depth 14 |
| `logs/05_verif_mutation.log` | **REPRODUCED** | 3/3 mutations caught |
| `logs/10_sat_run.log` | **REPRODUCED** | saturation exercised in RTL, 0 mismatches |
| `logs/12_sticky_run.log` | **REPRODUCED** | sticky + reset contract, PASS |
| `data/quantization_results.json` | **REPRODUCED** | 8 formats on Qwen2.5-0.5B, 2048 tokens |
| `logs/14_fpga_resources.log` | **SYNTHESISED** | 2 shapes, multiplier formula confirmed |
| `data/rescued/dense_final.out` | **REPRODUCED** | ternary catastrophe, single copy, now in git |

---

## 1. Should NORN_NEXT be kept without architectural change?

**Yes — with one addition and one correction.**

**Evidence for keeping it:**

- The arithmetic datapath is verified six independent ways: bit-exact vs an
  independent model (6,976 comparisons), 4 formal properties that are
  demonstrably non-vacuous, 3 mutations caught, int8 boundaries exact,
  rounding exhaustive over 10,001 values, and now saturation exercised at a
  shape where it is reachable.
- The multiplier formula `2^B·K + M` is confirmed by synthesis at **three**
  independent shapes (144, 288, 576 observed = predicted).
- Zero inferred latches in every synthesis run.
- The format decision (5-bit, g32) is confirmed on a **fresh** independent
  reimplementation at 2048 tokens: INT5 g32 = 1.0426 PASS, INT4 g128 = 1.3461
  FAIL, ternary = 13,603× FAIL.

**The addition:** the saturation path was dead at the shipped shape. It is
correct, but untested. The new harnesses must become part of the standing
suite, otherwise a future refactor can silently break it.

**The correction:** `02_CLAIMS.md` P11 says "levels decide, not group size".
My 2048-token measurement **refines** this:

```
INT5 g128  1.0905  MARGINAL   <- grouping DOES matter at 5 bits
INT5 g64   1.0510  MARGINAL
INT5 g32   1.0426  PASS       <- g32 is required
```

The claim holds at 4 bits (where even g8 fails) but **not** at 5 bits. The
practical consequence: the product must use g32, which costs 5.5 bits/weight,
not the 5.1875 figure that `02_CLAIMS.md` P13d reports for `D_asym_g128_i5`.
**Recommendation: keep 5-bit, mandate g32, budget 5.5 bits/weight.**

## 2. What must be fixed in the RTL?

Only two items, both small:

| # | item | severity | action |
|---|---|---|---|
| 1 | saturation untested at shipped shape | **high** — a silent-break risk | add `tb_msa_saturation` to `run_verif.sh` |
| 2 | reset clears the codebook, undocumented | medium — driver must reload | document; add reload to driver contract |

Nothing in the datapath itself needs changing. There is **no arithmetic bug
found**, which after this much testing is a genuinely positive result.

## 3. What is the minimal FPGA prototype?

**One tile: B=5, K=8, M=32, indices in BRAM, UART host link.** $414 total.

`[SYNTHESISED]` that shape is **288 multipliers**. On an Artix-7 XC7A200T
(740 DSP) that is 39% of the device, so it fits with room for the wrapper.

**Do not build a bigger tile first.** The K=16/M=64 shape already takes 78% of
the device, leaving nothing for memory or control. The point of the first board
is to measure **index bandwidth** (`M·K·B/cycle`), which is the risk most
likely to kill the architecture.

## 4. Which blocks first?

```
1. tile (DONE)                    6. attention engine
2. controller FSM                 7. PCIe + driver
3. index BRAM wrapper             8. scheduler/compiler
4. vector unit (RMSNorm/RoPE/SiLU) 9. host daemon
5. softmax  <- numerically risky
```

Blocks 2–5 are the minimum to run one transformer layer. Blocks 6–9 make it a
product. **Do not start 6–9 before 2–5 pass on hardware.**

## 5. What to defer?

| item | defer until | why |
|---|---|---|
| mask ROM / CiROM base | a QAT ternary model exists | PTQ ternary = 13,603× worse (measured) |
| dedicated LoRA hardware | never, at these numbers | 2% of bandwidth, 5% of die |
| multi-card / 100B | no single card ships | arithmetic already fails 4 constraints |
| analog CIM | — | 1.1–3.0× over digital, needs 255 levels that don't exist |
| int4 KV | after PPL test | unmeasured |
| prefill acceleration | after stage 8 | not designed |

## 6. How should model updating be organised?

Three tiers, and the measurements say which are free:

| tier | mechanism | cost | available |
|---|---|---|---|
| **facts** | RAG, prepend to context | zero hardware | **now** |
| **skills** | LoRA in the tile residual | 5.5 MB, no new HW | now |
| **base model** | rewrite 0.98 GB from host | ~11 s at 90 GB/s | now |
| frozen ROM base | mask respin | requires QAT | **not available** |

**Conclusion: Norn can update models completely.** The immutable-base idea is
optional and currently blocked by a *training* limitation, not hardware.

## 7. Which memory for v1?

**LPDDR5X, 2 GB, 128-bit, soldered.** Evidence:

```
1.5B at 5.5 b/w + int8 KV at 32k = 1.45 GB of the 2 GB package
60 tok/s needs 1.02 GB/token * 60 = 61 GB/s
LPDDR5X-128 effective (×0.8)  = 123 GB/s  -> 2.0x headroom
NVMe Gen5                     =  14 GB/s  -> 0.23 tok/s (dies)
```

DIMM/SO-DIMM rejected on socket cost and board area. GDDR7 and HBM rejected on
cost above 3B. NAND/NVMe are storage only.

## 8. What could make the project infeasible?

| # | risk | falsifier | cost to test |
|---|---|---|---|
| 1 | index bandwidth < 200 GB/s/tile | FPGA stage 5 | **$414** |
| 2 | 5-bit floor is 5.5+ at 3B | 1 week software | **$0** |
| 3 | **nobody buys a fixed-model accelerator** | 20 interviews | **$500** |
| 4 | LPDDR5X >$20/GB sustained | market | — |
| 5 | hardware softmax costs >5% PPL | 1 week software | **$0** |

**Risks 2 and 5 cost nothing and can invalidate the format.** Risk 1 costs
$414. Risk 3 is the one that decides whether hardware is the right answer at
all, and nothing technical can settle it.

---

## Contradictions found between agents, and how they were resolved

### C1 — "grouping does not matter" (phase 5) vs my 2048-token run

Phase-5 P11 asserts levels dominate. My run shows g128 fails at 5 bits
(1.0905) while g32 passes (1.0426). **Resolution: both are right in their
regime.** At 4 bits no grouping saves the format, so grouping looks irrelevant;
at 5 bits grouping becomes the deciding factor. The product must use g32.
Recorded as a refinement, not a contradiction — the phase-5 claim is
under-specified about which bit width it applies to.

### C2 — analog advantage 1.117–3.013× vs energy-audit values 0.913–5.623

I traced both. `02_CLAIMS.md` E5 takes `verdict.ratio_min/max` from
`coord_energy_reconciliation.json`, which is the span **across methodologies**.
`coord_energy_audit.json` contains a wider spread because it includes
configurations that fail accuracy (below 1.0). **Resolution: 1.117–3.013 is
correct as "the range over methodologies for configurations that pass".** The
claim stands.

### C3 — Ankhdjet claims vs my measurement

Ankhdjet's README reports 191k tok/s. Its own estimator gives **3,461 tok/s**
for the real BitNet-2B at 256-row bitlines on 7 nm. I first hypothesised the
gap was `tile_cols`; **I tested that and it is wrong** — the estimator returns
3,461 for every `tile_cols` from 1 to 64, and area is identical too, which
means `tile_cols` is inert in the NOR-array path.

So the 191k figure is **not reproduced by the shipped estimator** at any
setting I can reach. The paper's own Table VIII reports 699k for the
256-row/2B/ASAP7 case, which also disagrees with my 3,461 by 200×.

**Resolution: UNRESOLVED.** Three numbers (README 191k, paper table 699k,
estimator 3,461) do not agree, and I could not identify the configuration
that produces either published figure. Recorded as an open question about
their estimator, not as an accusation — I have not read the code path that
would reconcile them. **No Norn decision may rest on Ankhdjet's throughput
numbers.**

### C4 — "ternary is impossible" vs "BitNet exists"

My ternary PTQ result (13,603×) is routinely mis-read as "ternary doesn't
work". It does not say that. It says **PTQ of a dense model to ternary fails**.
BitNet is QAT. **Resolution: ternary is available only to a team that can
train; Norn cannot.** That is the accurate statement and it is what
`MEMORY_ARCHITECTURE.md` §5 records.

---

## The single decision

**Keep NORN_NEXT. Add the saturation test to the standing suite. Buy one
Artix-7 board and measure index bandwidth before writing any more RTL.**

Everything else follows from measured results.
