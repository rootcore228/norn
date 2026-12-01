# Finding P-002 — Digital energy ledger notes are not auditable

**Severity: MEDIUM** (numbers are plausible, but attribution cannot be verified from the note)
**Component:** `simulator/digital/backend.py` energy ledger notes
**Found by:** A5's energy-traceability audit; confirmed and diagnosed by coordinator
**Status:** OPEN — reported to A2

---

## Summary

A5's `test_digital_energy_events_are_traceable` requires that each `EnergyEvent`
carry a note from which the joule value can be *re-derived*: the formula, the
operand width, and the operand count. The digital backend's notes name the
operation but omit the width and count, so each value is consistent with several
different `(formula, width)` interpretations.

Example: `digital_sram/weight_read` = 2.048e-08 J with the note
`'l: 1 tile bytes from on-chip SRAM (striped over banks)'`. That value is
reproducible as `sram_read(bits=2, n=65536)`, or `sram_read(bits=4, n=32768)`, or
`bits=8, n=16384`, etc. The audit cannot determine which was intended, so it cannot
confirm the number.

## Reproduction

```bash
cd /home/meth/norn
./py - <<'EOF'
import numpy as np
from simulator.digital.backend import DigitalBackend, DigitalConfig
from norn.core.contracts import LayerShape, MatVecRequest
rng = np.random.default_rng(0); K, N = 128, 64
W = rng.normal(size=(N, K)) / np.sqrt(K); x = rng.normal(size=(1, K))
db = DigitalBackend(DigitalConfig(weight_bits=8, act_bits=8))
db.prepare(LayerShape("l", N, K), W)
db.linear(MatVecRequest("l", x=x))
for e in db.ledger.events[:8]:
    print(f"{e.component}/{e.operation}: {e.energy_j:.3e} J note={e.note!r}")
EOF
```

## Observed

| component/operation | J | note |
|---|---|---|
| controller/weight_quantisation | 8.192e-10 | `'l: offline weight quantisation + tiling'` |
| digital_sram/weight_program | 4.096e-08 | `'l: program quantised tile codes (striped across banks)'` |
| digital_mac/int8x8_mac | 2.458e-09 | `'l: 8192 MACs, 45nm table'` |
| digital_sram/weight_read | 2.048e-08 | `'l: 1 tile bytes from on-chip SRAM (striped over banks)'` |
| digital_sram/activation_read | 1.600e-10 | `'l: activation codes'` |
| digital_sram/output_write | 1.600e-10 | `'l: output codes'` |
| controller/requant | 6.400e-12 | `'l: integer requant per output'` |

None of these states bits-per-operand or operand count, so none is auditable.

## Secondary defect found while reproducing

`'l: 1 tile bytes from on-chip SRAM'` — the literal output is `"1 tile bytes"`.
That is an f-string whose `{...}` expression is either missing or evaluated to the
string `"1 tile"`. It is cosmetic, but it is also evidence that this note was
never read by anybody after it was written, which is exactly how an unauditable
energy ledger happens.

## Expected

Each note should be machine-checkable, e.g.

```
'layer l: sram_read(bytes=512, bits=4096, width=8b, n_codes=512)'
'layer l: mac_int8(count=8192, weight_bits=8, act_bits=8, acc_bits=32)'
```

The convention worth adopting project-wide: **`<operation>(<named operands>)`**,
because then the audit can parse it and recompute. That is a one-line change per
`ledger.add` call plus a helper, and it makes every digital energy figure in the
report defensible instead of merely plausible.

## Why this matters more than it looks

The entire project turns on energy. An energy ledger whose entries cannot be
recomputed is a list of plausible numbers, and a reviewer is right not to believe
it. The analog side has the same requirement and should be checked the same way.
This is a MEDIUM rather than a HIGH severity only because the underlying values
appear to be computed from the correct formulas — but "appears to be" is precisely
what the note was supposed to remove.
