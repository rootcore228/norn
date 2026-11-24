# `sim/` — simulation infrastructure (not started)

**Nothing here is implemented.** The simulation that *does* exist lives in
`verification/`, because it is bit-exact RTL comparison rather than
performance/architecture modelling.

## What belongs here

| component | purpose | depends on |
|---|---|---|
| `cycle_model.py` | cycle-accurate model of tiles + memory, to predict tok/s before hardware | `TECHNICAL_SPEC.md` |
| `prefill_mode.py` | models batching prompt tokens; answers `OPEN_QUESTIONS.md` Q3 | cycle model |
| `memory_model.py` | LPDDR5X controller model: bursts, refresh, bank conflicts | — |
| `power_model.py` | energy from measured activity, calibrated at FPGA stage 9 | cycle model |

## Why `cycle_model.py` is the highest-value missing piece

`../PERFORMANCE_MODEL.md` computes tok/s from bandwidth alone, which is correct
for batch-1 decode but says nothing about:
- whether the tile can be fed at line rate,
- how prefill behaves,
- where the stalls are.

A cycle model would answer `OPEN_QUESTIONS.md` Q3 (prefill) and Q5 (index
bandwidth) **before** the board arrives. That is 2 weeks of work that could
change the tile shape before $450 is spent.

## What is deliberately not here

No full-system simulator, no QEMU integration, no cycle-accurate DRAM model
beyond what a first-order bandwidth check needs. `../PERFORMANCE_MODEL.md` §1
shows that a bandwidth equation calibrated against two independent measurements
predicts within 5%; a detailed simulator would be more precise and less useful.
