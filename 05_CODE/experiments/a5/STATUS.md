# A5 STATUS

Statuses use exactly the words from `docs/COMPONENT_CONTRACT.md` §7.

**Definition used here:** `COMPLETE` = implemented + independently tested + at
least one saved run I can point at. Anything less is `PARTIAL`. `UNAUDITED` means
the module exists but this agent has not exercised it. `NOT IMPLEMENTED` means the
module was absent when the audit ran. `BLOCKED` means a defect prevented the audit
from proceeding.

## Verification infrastructure (this agent's own deliverables)

| Deliverable | Status | Evidence |
|---|---|---|
| Differential engine (7 workload families, 5 metrics) | **COMPLETE** | `differential.py`, 64 self-tests in `test_differential_engine.py` |
| Statistical protocol (Welch, bootstrap, multi-seed, n=1 refusal) | **COMPLETE** | `stats.py`, 37 tests incl. CI coverage calibration |
| Golden reference data (10 cases, hashed manifest) | **COMPLETE** | `golden/MANIFEST.json`, 34 tests |
| Oracle-isolation AST test | **COMPLETE** | `test_oracle_isolation.py`, 6 tests |
| Independent physics re-derivation | **COMPLETE** | `test_independent_physics.py`, 26 tests, agrees to 2.9e-16 |
| Independent arithmetic re-derivation | **COMPLETE** | `test_independent_arithmetic.py`, 181 cases |
| Energy-audit harness | **COMPLETE** | `benchmarks/energy/audit.py`, verdicts on 2 ledgers |
| Benchmark harness (fingerprint, --reproduce, --list, never overwrite) | **COMPLETE** | `benchmarks/harness.py`, 8 registered benchmarks |
| Stress / resource tests | **COMPLETE** | `tests/stress/`, incl. the V-003 capacity boundary |
| Numerical stability tests | **COMPLETE** | `tests/numerical/test_independent_stability.py` |
| "Not a matmul" proof | **COMPLETE** | `test_audit_analog_premise.py`, 9 tests, **PASSED** |

## Components audited

| Component | Status | Basis |
|---|---|---|
| Oracle (`simulator/mathematical/reference.py`) | **PARTIAL** | isolation verified; V-002 rank bug open |
| Fixed-point primitives | **COMPLETE** | 181 independent cases |
| Energy ledger | **COMPLETE** | provenance enforced and independently audited |
| Digital quantiser | **PARTIAL** | exercised through the backend, not unit-audited in isolation |
| Digital MAC | **COMPLETE** | exact vs int64 up to K=4096; formula proven tight |
| Digital tiling | **COMPLETE** | works at 1024×1024 after V-003 fix |
| Digital requant | **PARTIAL** | exercised through the backend only |
| Digital memory model | **COMPLETE** | energy events now fully traceable (V-004 resolved) |
| Digital scheduler | **COMPLETE** | events verified reproducible |
| Digital backend | **COMPLETE** | 31–43 dB SQNR, deterministic, 1024×1024 prepares |
| ReRAM device model | **PARTIAL** | exercised via analog backend; no independent unit audit |
| Analog solver | **COMPLETE** | 2.9e-16 agreement with an independent nodal model |
| Analog crossbar | **COMPLETE** | transpose/differential/geometry exercised |
| Analog ADC | **PARTIAL** | V-014 (6-bit default), V-019 (log10 warning) |
| Analog DAC | **PARTIAL** | exercised via backend only |
| Analog TIA | **PARTIAL** | exercised via backend only |
| Analog calibration | **PARTIAL** | per-tile gain removed (V-001 resolved); sparse still weak |
| Analog backend | **EXPERIMENTAL** | 11–18 dB on 5/6 families, −1.4 dB sparse (V-018) |
| Transformer runtime | **PARTIAL** | pipeline runs; V-007 constructor defect; Q3 unmeasured |
| Hybrid backend | **PARTIAL** | V-008: no default constructor, not differentially measured |
| Tokenizer | **UNAUDITED** | exists, not exercised |
| KV cache | **UNAUDITED** | exists, not exercised |
| ROM-CIM memory | **UNAUDITED** | exists, no harness |
| NAUU | **NOT IMPLEMENTED** | absent from disk |
| Controller | **NOT IMPLEMENTED** | absent from disk |
| NoC / interconnect | **NOT IMPLEMENTED** | absent from disk |
| System simulator | **UNAUDITED** | not exercised |

## Findings summary

| Severity | Raised | Resolved | Open |
|---|---|---|---|
| CRITICAL | 3 | 3 | **0** |
| HIGH | 4 | 2 | **2** (V-002, V-018) |
| MEDIUM | 9 | 1 | 8 |
| INFO | 4 | — | 4 verified positives |
| **Total** | **20** | **6** | **10 non-INFO open** |

## Test suite

```bash
./py -m pytest tests/regression tests/stress -q     # all green
```

`./py -m pytest tests/regression tests/stress -q` → **468 passed, 0 failed.**

| Suite | Passing | Failing |
|---|---|---|
| `tests/regression/` | **452** | 0 |
| `tests/stress/` | **16** | 0 |
| `tests/integration/test_audit_analog_premise.py` | 9 | 0 |
| `tests/integration/test_audit_backends.py` | 18 | 0 (1 skip: sparse, tracked by V-018) |
| `tests/integration/test_audit_digital.py` | 38 | 0 |
| `tests/numerical/test_independent_stability.py` | 13 | 1 (V-016 prepare idempotency) |
