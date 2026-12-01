# A5 — Independent Verification & Red Team

## What this directory is

The verification harness and its raw output. Written from
`docs/COMPONENT_CONTRACT.md` and the float64 oracle, **not** from the other
agents' code, so that a shared bug between an implementation and its judge cannot
hide.

## Layout

```
experiments/a5/
  README.md                 this file
  STATUS.md                 component-by-component status table
  HANDOFF.md                what works, what doesn't, what's next
  report_section.md         the section for the final report
  run_audit.py              the experiment script (writes raw_data/audit_sweep.json)
  raw_data/
    findings.json           machine-readable finding ledger (19 entries)
    audit_sweep.json        the last full audit sweep
```

The test and benchmark code these produce lives outside this directory, in the
agent's owned areas:

```
tests/regression/
  differential.py           backend-vs-oracle engine, 7 workload families
  stats.py                  Welch t-test, bootstrap CI, multi-seed protocol
  test_oracle_isolation.py  AST proof the oracle imports no hardware code
  test_independent_physics.py  hand-built nodal model vs analog solver
  test_independent_arithmetic.py  accumulator width, RNE, saturation, 2's complement
  test_differential_engine.py  tests for the engine itself
  test_stats_protocol.py    tests for the statistics (incl. CI coverage calibration)
  test_golden_data.py       frozen baseline
  golden/                   10 .npz cases + MANIFEST.json (hashes + seed)

tests/stress/               memory, scaling, determinism, pathological inputs
tests/numerical/test_independent_stability.py   determinism, degradation, denormals
tests/integration/test_audit_*.py               per-subsystem audits

benchmarks/harness.py       runnable runner, fingerprint, --reproduce, --list
benchmarks/{arithmetic,crossbar,quantization,memory,llm,energy}/run_*.py
benchmarks/energy/audit.py  independent energy re-derivation
benchmarks/results/         every run, timestamped, never overwritten
```

## How to run everything

```bash
cd /home/meth/norn

# the verification suite
./py -m pytest tests/regression tests/stress -q

# the audits (findings are expected here)
./py -m pytest tests/integration/test_audit_*.py tests/numerical/test_independent_*.py -q

# the experiment: full sweep -> raw_data/audit_sweep.json
./py experiments/a5/run_audit.py

# all benchmarks -> benchmarks/results/*.json
./py benchmarks/harness.py all

# regenerate the frozen golden baseline (only when the oracle changes on purpose)
./py tests/regression/golden/generate_golden.py
./py tests/regression/golden/generate_golden.py --check
```

## The three results that matter

1. **The analog solver is real.** An independently hand-built nodal model agrees
   with `simulator/analog/solver.py` to **2.9e-16 relative**. The analog path is
   not a matmul: stubbing `solve_nodal` to zero collapses the backend output to
   the ADC floor.
2. **The ADC dominates analog energy** (93–95 %), and the crossbar is 0.01–0.05 %.
   This is the project's central energy result and it is negative for the premise.
3. **The analog path does not meet the project's own 50 dB Q1 bar** at any tested
   tile size; best measured is 15.3 dB. Five of six workload families sit at
   11–18 dB; sparse weights are at −1.4 dB because dead columns read ±0.185.

## What is not done

See `HANDOFF.md`. In short: the hybrid backend is unaudited, the NAUU / controller
/ NoC modules did not exist, the tokenizer / KV cache / ROM-CIM are unexercised,
and no analog end-to-end model accuracy (Q3) has been measured.
