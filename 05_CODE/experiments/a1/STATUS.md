# experiments/a1 — STATUS

Statuses use exactly the contract's vocabulary (§7). `COMPLETE` means implementation +
unit tests + at least one integration run with saved results. Everything here is a
**cost model**: no silicon, no power meter.

Last run: `./py experiments/a1/run_roofline.py` → 96 rows, 4 output files in `raw_data/`.
Tests: `./py -m pytest tests/unit/test_architecture.py -q` → 28 passed.

## Deliverables

| item | status | evidence |
|---|---|---|
| `norn/core/architecture.py` — `TileGeometry`, `ChipConfig`, `SystemConfig`, `ModelPreset`, presets, systems | COMPLETE | `tests/unit/test_architecture.py` 28 passed |
| `tests/unit/test_architecture.py` | COMPLETE | 28 passed, includes the tile-size tradeoff with computed crossing point |
| `experiments/a1/run_roofline.py` | COMPLETE | writes `roofline.json` (96 rows + 2 sensitivity sweeps + 21-point seq sweep), `roofline.csv`, `seq_sweep.csv`, 3 PNGs |
| `research/hypotheses.md` | COMPLETE | H1-H6 with thresholds, deciding experiments, verdicts where the model can speak |
| `research/assumptions.md` | COMPLETE | A1-A15 with derivation, failure mode, falsifying experiment |
| `research/literature_review.md` | COMPLETE | 12 sources, per-source: taken / doubted / verified-here |
| `docs/design_decisions.md` | COMPLETE | ADR-001..010 |
| `docs/system_architecture.md` | COMPLETE | block diagram, memory hierarchy, per-hop dataflow, roofline numbers |
| `docs/dataflow.md` | COMPLETE | one decode step, 10 hops, joules and bytes per hop |
| `docs/limitations.md` | COMPLETE | L1-L12, each classified by whether it could reverse a conclusion |
| `docs/roadmap.md` | COMPLETE | phases 0-8 with exit criteria |

## What is measured vs modelled

| quantity | status | note |
|---|---|---|
| every joule in `roofline.json` | **estimated** | published component figures + geometric cost model |
| every latency in `roofline.json` | **estimated lower bound** | `latency_is_lower_bound: true` on every row |
| parameter counts of the 4 presets | exact integer arithmetic | asserted within 15% of stated scale |
| device geometry, area, RC | assumed constants | A1-A7 in `research/assumptions.md` |
| script wall-clock (0.02 s) | **simulation time** | never hardware latency, never energy |

There is **zero** `measured` energy. `EnergyLedger` raises if anyone tries.

## Hypotheses

| id | hypothesis | status | why |
|---|---|---|---|
| H1 | analog CIM wins FFN MATVEC | PARTIAL | cost model says yes at batch 1 (6.4x/17.6x), no at batch ≥8 for 125M (0.56x); needs A3 electrical solve |
| H2 | attention stays digital | PARTIAL (energy case falsified) | full-analog is 0.42-0.71x cheaper on energy; accuracy case untested |
| H3 | hybrid beats all-digital ≥2x | PARTIAL | holds for 7B only; fails 1.3B at batch ≥8 and 125M everywhere against the NVM-digital control |
| H4 | ROM-CIM removes weight movement | PARTIAL | residency benefit is large but the NVM read energy (A10) is unmeasured and is the deciding constant |
| H5 | NAUU avoids reprogramming | NOT IMPLEMENTED | no write/endurance model exists; A4 owns it |
| H6 | multi-chip scales efficiently | PARTIAL (fails its own bar) | SerDes is 9.6% (1.3B) and 14.1% (7B) of per-token energy at batch 1, vs a 5% threshold |

## Known gaps, ranked by severity

1. **ADC bank feasibility is not solved and probably fatal.** 1.02 kW/chip, 97.1% of die
   area. `docs/limitations.md` L3. This is the top item in `docs/roadmap.md` phase 4.
2. **No leakage model.** At 0.05 W/mm² the reference system leaks ~169 W, which exceeds
   every dynamic energy in the study. L1.
3. **No accuracy model.** Nothing here says 6-bit analog preserves model quality. L4.
4. **IR drop is an ideal lower bound,** not a solve. L5.
5. **Sequence length: baseline 2048, now swept 256-16384.** L6 — the crossbar gain falls
   from 10.67x to 2.19x (1.3B) as context grows, because the KV read is linear in length.
   The main grid still uses one `seq_len`; the sweep is a separate axis.
6. **No write/endurance model,** so H5 cannot be evaluated. L9.
