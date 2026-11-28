# Full Technical Report — Architecture Selection

Detailed reports, in reading order:

| # | report | answers |
|---|---|---|
| 1 | `E1_MSA_VS_INT5_MAC.md` | are MSA and MAC the same function; what does each cost |
| 2 | `E2_TILE_COUNT.md` | how many tiles are needed; what is TTFT |
| 3 | `E3_QUANTIZATION.md` | which bit width passes, with confidence intervals |
| 4 | `E4_FIXED_POINT.md` | which scale format; where the error comes from |
| 5 | `E5_VERIFICATION.md` | do the RTL fixes hold under regression |
| 6 | `INDEPENDENT_REVIEW.md` | what survived an adversarial pass |
| 7 | `LIMITATIONS.md` | what is unknown |
| 8 | `CLAIMS_REGISTER.md` | every number, re-audited |
| — | `../DECISION/FINAL_ARCHITECTURE_DECISION.md` | the decision |

## Experiment index

| id | experiment | level | result |
|---|---|---|---|
| E1a | MSA ≡ INT5 MAC equivalence, 10,000 vectors | L2 | **identical** |
| E1b | Yosys synthesis, 3 shapes, both architectures | L3 | `2^B·K+M` and `M·K+M` exact |
| E1c | isolated 32:1 mux measurement | L3 | 1,113 cells (16-bit) |
| E2a | bytes/token per model, exact | L1 | 1.22 / 2.30 / 3.76 GB |
| E2b | tiles to saturate DRAM | L1 | 2 / 3 / 4 |
| E2c | TTFT with bottleneck identified | L1 | 1.0–6.9 s |
| E3 | format sweep, 20×2 windows, bootstrap CI | L2 | INT5 fails, INT6 passes |
| E3/1.5B | same at 1.5B | — | **BLOCKED** |
| E4 | scale formats; error source | L2 | truncation, not width |
| E5 | regression per bug + mutation | L3 | PASS, catches revert |
| E6 | transistor recount (ASIC) | L1 | 3.63× not 39× |
| R | adversarial self-review, 10 checks | L2 | 1 broken (INT6 generalisation) |

## The four numbers to remember

```
1.00×   MSA's multiplier advantage at M = 2^B (exactly zero)
3.63×   MSA's area cost versus a MAC tile, in transistors
1.0669  INT5 g32 PPL ratio, CI [1.0575, 1.0764] -- gate failed
1.0372  INT6 g64 PPL ratio, CI [1.0297, 1.0444] -- the first passing format
```

## Reproduce everything

```bash
cd NORN_ENGINEERING/ARCHITECTURE_SELECTION
../../05_CODE/py EXPERIMENTS/E1/verify_equivalence.py        # L2
../../05_CODE/py EXPERIMENTS/E1/syn_e1.py                    # L3, ~20 min
../../05_CODE/py EXPERIMENTS/E2/tile_count_model.py          # L1
../../05_CODE/py EXPERIMENTS/E2/ttft_model.py                # L1
../../05_CODE/py EXPERIMENTS/E3/format_sweep.py --only INT5_g32  # L2, ~10 min
../../05_CODE/py EXPERIMENTS/E4/scale_study.py               # L2
bash VERIFICATION/run_regression.sh                          # L3
../../05_CODE/py EXPERIMENTS/E6/asic_recount.py              # L1
../../05_CODE/py VERIFICATION/falsify.py                     # review
```

Tools: Verilator 5.048, Yosys 0.62, Python 3.13.15, numpy 2.5.4, torch 2.15.0.
